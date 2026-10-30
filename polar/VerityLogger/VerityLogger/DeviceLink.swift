import Foundation
import SwiftUI
import UIKit
import CoreBluetooth
@preconcurrency import UserNotifications
@preconcurrency import PolarBleSdk

enum ConnState: String {
    case disconnected = "нет связи"
    case connecting = "подключение…"
    case connected = "подключён"
}

/// Что показывается на экране про каждый поток.
struct StreamStats {
    var count = 0
    var hz = 0.0
    var last: Date?
    var fs: Int?            // частота, о которой договорились с датчиком
    fileprivate var countAtTick = 0
}

/// Последнее уведомление стандартного сервиса пульса (H10).
struct HrStatus {
    var bpm: Int
    var rrMs: Int?
    var contact: Bool?
    var at: Date
}

/// Немного времени в фоне, чтобы iOS не усыпила приложение посреди перезапуска потоков.
@MainActor
final class BackgroundTime {
    private var id = UIBackgroundTaskIdentifier.invalid
    init(_ name: String) {
        id = UIApplication.shared.beginBackgroundTask(withName: name) { [weak self] in self?.end() }
    }
    func end() {
        guard id != .invalid else { return }
        UIApplication.shared.endBackgroundTask(id)
        id = .invalid
    }
}

/// Один датчик: связь, режим SDK (Verity), потоки, запись, перезапуски, тревоги, график.
/// Verity и H10 работают независимо: у каждого своя папка сессии, свои уведомления и своя кнопка записи.
@MainActor
final class DeviceLink: ObservableObject {
    // Допустимые частоты (документация Polar BLE SDK)
    static let ppgRatesSDK = [28, 44, 55, 135, 176]
    static let accRatesSDK = [26, 52, 104, 208, 416]
    static let accRanges = [2, 4, 8, 16]
    static let gyroRatesSDK = [26, 52, 104, 208, 416]
    static let gyroRanges = [250, 500, 1000, 2000]
    static let h10AccRates = [25, 50, 100, 200]
    static let h10AccRanges = [2, 4, 8]
    static let h10EcgRate = 130
    /// Столько секунд без данных — и iOS покажет уведомление, даже если приложение выгружено.
    static let noDataAlarm: TimeInterval = 180
    /// Напоминание, если после «Зарядка — начало» / «Пояс снят» данные так и не вернулись.
    static let pauseAlarm: TimeInterval = 3 * 3600
    /// Связь есть, а данных нет столько секунд — поток перезапускается.
    static let stallTimeout: TimeInterval = 30

    let role: DeviceRole
    unowned let hub: PolarController
    private var api: PolarBleApi { hub.api }
    private let defaults = UserDefaults.standard

    // ---- настройки, сохраняются между запусками (у Verity — под прежними ключами) ----
    @Published var useSdkMode: Bool {
        didSet {
            defaults.set(useSdkMode, forKey: key("useSdkMode"))
            if useSdkMode { ppgRate = 176 } else { ppgRate = 55; accRate = 52; accRange = 8; gyroRate = 52; gyroRange = 2000 }
        }
    }
    @Published var ppgRate: Int { didSet { defaults.set(ppgRate, forKey: key("ppgRate")) } }
    @Published var accRate: Int { didSet { defaults.set(accRate, forKey: key("accRate")) } }
    @Published var accRange: Int { didSet { defaults.set(accRange, forKey: key("accRange")) } }
    @Published var useGyro: Bool { didSet { defaults.set(useGyro, forKey: key("useGyro")) } }
    @Published var gyroRate: Int { didSet { defaults.set(gyroRate, forKey: key("gyroRate")) } }
    @Published var gyroRange: Int { didSet { defaults.set(gyroRange, forKey: key("gyroRange")) } }
    @Published var useHr: Bool { didSet { defaults.set(useHr, forKey: key("useHr")) } }

    // ---- датчик ----
    @Published private(set) var deviceId: String?
    @Published private(set) var deviceName: String?
    @Published private(set) var conn: ConnState = .disconnected
    @Published private(set) var connSince = Date()
    @Published private(set) var battery: Int?
    @Published private(set) var firmware: String?
    @Published private(set) var sdkModeOn: Bool?

    // ---- запись ----
    @Published private(set) var isRecording: Bool
    @Published private(set) var sessionName: String?
    @Published private(set) var sessionStart: Date?
    @Published private(set) var stats: [StreamKind: StreamStats] = [:]
    @Published private(set) var ppgLayout: String?
    @Published private(set) var preview = WaveBuffer()
    @Published private(set) var hr: HrStatus?
    @Published private(set) var sessionBytes: Int64 = 0
    @Published private(set) var writeError: String?
    @Published private(set) var disconnects = 0
    @Published private(set) var lastMark: String?
    /// Датчик на зарядке (Verity) или пояс снят (H10): тревога «нет данных» отложена.
    @Published private(set) var pausedSince: Date?
    /// Датчик подключён, но нужных сервисов нет (например, H10 в режиме обновления прошивки) — текст для экрана.
    @Published private(set) var problem: String?
    /// Ход обновления прошивки — показывается на экране датчика; nil — обновления не было.
    @Published private(set) var firmwareStatus: String?
    func setFirmwareStatus(_ s: String?) { firmwareStatus = s }

    private var ready = Set<PolarBleSdkFeature>()
    private var connectedAt = Date.distantFuture
    /// Столько секунд после подключения ждём, пока SDK объявит готовность; потом пробуем запускать сами.
    static let readyGrace: TimeInterval = 15
    private struct Running { let token: UUID; let task: Task<Void, Never> }
    private var running: [StreamKind: Running] = [:]
    /// Параметры потоков текущего подключения; пусто — значит, заново включить режим SDK и выбрать частоты.
    private var settings: [StreamKind: (setting: PolarSensorSetting?, fs: Int)] = [:]
    private var startedAt: [StreamKind: Date] = [:]
    private var starting = false
    private var startScheduled = false
    private var startFailures = 0
    private var streamFailures: [StreamKind: Int] = [:]   // поток падал, не дав ни одной пачки
    private var unavailable = Set<StreamKind>()            // датчик этот поток не отдаёт (до переподключения)
    /// Меняется при каждом подключении и обрыве: запуск потоков, начатый до обрыва, не должен довершиться после.
    private var connGeneration = 0
    private var ppgTypesSeen = Set<PpgDataType>()
    private var deviceInfo: [String: String] = [:]     // Device Information Service: UUID → значение
    private var lastChargeState: String?
    private var writer: RecordingWriter?
    private var previewOn = true
    private var alarmArmedAt = Date.distantPast
    private var lowBatteryWarned = false
    /// Момент прихода пачки и сколько отсчётов было до неё — за последние 20 с. Частота на экране считается
    /// между приходами пачек, поэтому не скачет от того, что ACC и гироскоп приходят пачками по 1–2 с.
    private var rateHistory: [StreamKind: [(Date, Int)]] = [:]
    /// Переподключений подряд без единой пачки — после двух следующие реже (датчик, похоже, неисправен).
    private var fruitlessReconnects = 0

    init(role: DeviceRole, hub: PolarController) {
        self.role = role
        self.hub = hub
        let d = UserDefaults.standard
        func k(_ name: String) -> String { role == .verity ? name : "h10.\(name)" }
        let verity = role == .verity
        useSdkMode = verity ? (d.object(forKey: k("useSdkMode")) as? Bool ?? true) : false
        ppgRate = d.object(forKey: k("ppgRate")) as? Int ?? 176
        accRate = d.object(forKey: k("accRate")) as? Int ?? (verity ? 52 : 50)
        accRange = d.object(forKey: k("accRange")) as? Int ?? 8
        useGyro = verity ? (d.object(forKey: k("useGyro")) as? Bool ?? true) : false
        gyroRate = d.object(forKey: k("gyroRate")) as? Int ?? 52
        gyroRange = d.object(forKey: k("gyroRange")) as? Int ?? 2000
        useHr = verity ? false : (d.object(forKey: k("useHr")) as? Bool ?? true)
        deviceId = d.string(forKey: k("deviceId"))
        deviceName = d.string(forKey: k("deviceName"))
        isRecording = d.bool(forKey: k("isRecording"))
        sessionName = d.string(forKey: k("sessionName"))
        sessionStart = (d.object(forKey: k("sessionStart")) as? Double).map { Date(timeIntervalSince1970: $0) }
    }

    /// Ключ настройки: у Verity прежние имена (продолжить идущую запись после обновления), у H10 — с приставкой.
    private func key(_ name: String) -> String { role == .verity ? name : "h10.\(name)" }

    /// Вызывается один раз после создания обоих датчиков.
    func resume() {
        if isRecording, let name = sessionName {
            // приложение перезапустилось посреди записи — продолжаем ту же сессию
            do {
                writer = try RecordingWriter(dir: Paths.recordings.appendingPathComponent(name), device: role)
                log("Продолжаю запись \(name) после перезапуска приложения")
                Task { await writer?.event("app_relaunched") }
            } catch {
                setWriteError("не открывается папка записи \(name): \(error.localizedDescription)")
            }
            connect()
        } else if deviceId != nil {
            connect()
        }
    }

    func log(_ s: String) { hub.log("\(role.short) · \(s)") }

    // MARK: - подключение

    func select(_ d: FoundDevice) {
        if let old = deviceId, old != d.id { try? api.disconnectFromDevice(old) }
        deviceId = d.id
        deviceName = d.name
        defaults.set(d.id, forKey: key("deviceId"))
        defaults.set(d.name, forKey: key("deviceName"))
        firmware = nil
        battery = nil
        deviceInfo = [:]
        log("Выбран датчик \(d.name)")
        connect()
    }

    /// Для проверки с Mac: разорвать связь (SDK сам не переподключится, пока не вызовут connect()).
    func disconnectForTest() {
        guard let id = deviceId else { return }
        log("Проверка с Mac: отключаюсь от датчика")
        try? api.disconnectFromDevice(id)
    }

    func connect() {
        guard let id = deviceId else { return }
        if conn == .disconnected { setConn(.connecting) }
        do { try api.connectToDevice(id) }
        catch { log("Подключение: \(error.localizedDescription)"); setConn(.disconnected) }
    }

    private func setConn(_ s: ConnState) {
        guard s != conn else { return }
        conn = s
        connSince = Date()
    }

    // MARK: - запись

    var settingsSummary: String {
        switch role {
        case .verity:
            return "sdk=\(useSdkMode) ppg=\(ppgRate)Hz acc=\(accRate)Hz range=\(accRange)g"
                + (useGyro ? " gyro=\(gyroRate)Hz range=\(gyroRange)dps" : " gyro=off")
        case .h10:
            return "ecg=\(Self.h10EcgRate)Hz acc=\(accRate)Hz range=\(accRange)g hr=\(useHr ? "on" : "off")"
        }
    }

    /// Потоки, которые пишутся при текущих настройках.
    var enabledKinds: [StreamKind] {
        switch role {
        case .verity: useGyro ? [.ppg, .acc, .gyro] : [.ppg, .acc]
        case .h10: useHr ? [.ecg, .acc, .hr] : [.ecg, .acc]
        }
    }

    /// Без этих потоков запись не имеет смысла; остальные (гироскоп, пульс H10) — по возможности.
    private func isOptional(_ kind: StreamKind) -> Bool { kind == .gyro || kind == .hr }

    private func requestedRate(_ kind: StreamKind) -> Int {
        switch kind {
        case .ppg: ppgRate
        case .acc: accRate
        case .gyro: gyroRate
        case .ecg: Self.h10EcgRate
        case .hr: 1
        }
    }

    /// Сколько байт в сутки занимает запись: на отсчёт 8 байт времени + 4 байта на канал
    /// (пульс H10 — около 1.3 RR в секунду плюс заголовок пачки на каждое уведомление).
    var bytesPerDay: Double {
        enabledKinds.reduce(0.0) { sum, kind in
            if kind == .hr { return sum + 1.3 * Double(8 + 4 * kind.channels) * 86400 + 14 * 86400 }
            return sum + Double(stats[kind]?.fs ?? requestedRate(kind)) * Double(8 + 4 * kind.channels) * 86400
        }
    }

    /// Начать запись в подпапку этого датчика внутри текущей записи (Recordings/rec_…/Verity или …/H10).
    /// Если другой датчик уже пишет — в его папку; если нет — PolarController заводит новую.
    func startRecording(at start: Date = Date()) {
        guard deviceId != nil, !isRecording else { return }
        let name = hub.recordingFolder(startingAt: start) + "/" + role.folderName
        do {
            writer = try RecordingWriter(dir: Paths.recordings.appendingPathComponent(name), device: role)
        } catch {
            log("Не удалось создать папку записи: \(error.localizedDescription)")
            return
        }
        sessionName = name
        sessionStart = start
        defaults.set(name, forKey: key("sessionName"))
        defaults.set(start.timeIntervalSince1970, forKey: key("sessionStart"))
        isRecording = true
        defaults.set(true, forKey: key("isRecording"))
        stats = [:]; disconnects = 0; hr = nil
        writeError = nil; lastMark = nil; pausedSince = nil
        lowBatteryWarned = false
        hub.recordingStarted()
        Task {
            let ok = (try? await UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound])) ?? false
            hub.setNotificationsAllowed(ok)
            if isRecording { armNoDataAlarm(force: true) }
        }
        log("Запись начата: \(name) (\(settingsSummary))")
        let dis = deviceInfo.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }.joined(separator: " ")
        let device = "\(deviceName ?? "?") id=\(deviceId ?? "?") fw=\(firmware ?? "?") battery=\(battery.map(String.init) ?? "?") \(dis)"
        Task { await writer?.event("recording_start", details: "\(settingsSummary) \(device)") }
        if conn == .connected { maybeStartStreams() } else { connect() }
    }

    func stopRecording() {
        guard isRecording else { return }
        isRecording = false
        defaults.set(false, forKey: key("isRecording"))
        cancelStreams()
        // режим SDK сейчас будет выключен — следующая запись должна заново его включить и выбрать частоты
        // (иначе она попросит у датчика в обычном режиме 176 Гц и получит «Invalid Sample rate»)
        settings = [:]
        unavailable = []
        streamFailures = [:]
        startFailures = 0
        disarmAlarms()
        pausedSince = nil
        let w = writer
        writer = nil
        let id = deviceId
        let wasSdk = sdkModeOn == true
        let kinds = enabledKinds
        Task {
            await w?.event("recording_stop")
            await w?.close()
            guard let id, conn == .connected, !isRecording else { return }
            if role == .h10 {
                // остановить измерения на самом H10: иначе он продолжает слать ЭКГ и тратит батарейку
                for kind in kinds { if let t = Self.pmdType(kind) { try? await api.stopStreaming(id, type: t) } }
                return
            }
            // вернуть датчику встроенные алгоритмы. Пауза: пока на датчике идёт поток,
            // режим SDK не переключается (ERROR_INVALID_STATE), а SDK останавливает потоки не сразу
            guard wasSdk else { return }
            try? await Task.sleep(for: .seconds(2))
            guard !isRecording, conn == .connected else { return }
            do { try await api.disableSDKMode(id); sdkModeOn = false; log("Режим SDK выключен") }
            catch { log("Не удалось выключить режим SDK: \(error)") }
        }
        log("Запись остановлена")
        hub.recordingStopped()
    }

    // MARK: - отметки

    /// Отметки, которые относятся только к этому датчику.
    var deviceMarks: [String] {
        switch role {
        case .verity: ["Датчик снят", "Датчик надет", "Зарядка — начало", "Зарядка — конец"]
        case .h10: ["Пояс снят", "Пояс надет"]
        }
    }
    private var pauseStartMark: String { role == .verity ? "Зарядка — начало" : "Пояс снят" }
    private var pauseEndMark: String { role == .verity ? "Зарядка — конец" : "Пояс надет" }

    func mark(_ label: String) {
        guard isRecording else { return }
        lastMark = "\(label) — \(Date().formatted(date: .omitted, time: .standard))"
        log("Отметка: \(label)")
        Task { await writer?.event("mark", details: label) }
        if label == pauseStartMark {
            beginPause()
        } else if label == pauseEndMark {
            pausedSince = nil
            armNoDataAlarm(force: true)
        }
    }

    /// Датчик снят или на зарядке — вместо тревоги через 3 минуты напоминание через 3 часа.
    private func beginPause() {
        guard pausedSince == nil else { return }
        pausedSince = Date()
        let hours = Int(Self.pauseAlarm / 3600)
        if role == .verity {
            notify("nodata", "Датчик Verity всё ещё на зарядке?",
                   "Прошло \(hours) ч с начала зарядки, а данных нет. Надень датчик — запись продолжится сама.",
                   after: Self.pauseAlarm)
        } else {
            notify("nodata", "H10 всё ещё снят?",
                   "Прошло \(hours) ч, а данных с H10 нет. Надень пояс (смочи электроды) или останови запись H10.",
                   after: Self.pauseAlarm)
        }
    }

    func scenePhaseChanged(_ phase: ScenePhase) {
        previewOn = phase == .active
        if !previewOn { preview.clear() }
        if phase == .background { Task { await writer?.flush() } }
    }

    // MARK: - потоки

    @discardableResult
    private func maybeStartStreams() -> Task<Void, Never>? {
        guard isRecording, conn == .connected, !starting, let id = deviceId else { return nil }
        let hrReady = ready.contains(.feature_hr) || api.isFeatureReady(id, feature: .feature_hr)
        let missing = enabledKinds.filter { running[$0] == nil && !unavailable.contains($0) && ($0 != .hr || hrReady) }
        guard !missing.isEmpty else { return nil }
        // SDK объявляет готовность только в первые 10 с после подключения; не успел — пробуем сами:
        // не выйдет — сработают обычные повторы и переподключение
        let waited = Date().timeIntervalSince(connectedAt) > Self.readyGrace
        let streamingReady = waited || ready.contains(.feature_polar_online_streaming)
            || api.isFeatureReady(id, feature: .feature_polar_online_streaming)
        let sdkReady = role != .verity || !useSdkMode || waited || ready.contains(.feature_polar_sdk_mode)
            || api.isFeatureReady(id, feature: .feature_polar_sdk_mode)
        guard streamingReady, sdkReady else { return nil }
        starting = true
        let generation = connGeneration
        return Task {
            await startStreams(id, missing, generation)
            starting = false
            // пока шёл запуск, связь рвалась и вернулась: вызовы после переподключения ушли впустую
            if generation != connGeneration { maybeStartStreams() }
        }
    }

    private func startStreams(_ id: String, _ kinds: [StreamKind], _ generation: Int) async {
        do {
            if settings.isEmpty {
                if role == .verity {
                    // новое подключение: после зарядки датчик выходит из режима SDK — включаем заново
                    if useSdkMode {
                        if !(try await api.isSDKModeEnabled(id)) { try await api.enableSDKMode(id) }
                    } else if (try? await api.isSDKModeEnabled(id)) == true {
                        try await api.disableSDKMode(id)
                    }
                }
                var avail: [StreamKind: PolarSensorSetting] = [:]
                for kind in enabledKinds {
                    guard let type = Self.dataType(kind) else { continue }   // у пульса H10 настроек нет
                    if isOptional(kind) {
                        // гироскоп — не повод останавливать PPG и ACC: не отдаёт настройки — пишем без него
                        do { avail[kind] = try await api.requestStreamSettings(id, feature: type) }
                        catch { unavailable.insert(kind); log("\(kind.label): датчик не отдаёт настройки, пишу без него — \(error)") }
                    } else {
                        avail[kind] = try await api.requestStreamSettings(id, feature: type)
                    }
                }
                guard generation == connGeneration else { return }
                if role == .verity { sdkModeOn = useSdkMode }
                let want: [StreamKind: [PolarSensorSetting.SettingType: UInt32]] = [
                    .ppg: [.sampleRate: UInt32(ppgRate)],
                    .acc: [.sampleRate: UInt32(accRate), .range: UInt32(accRange)],
                    .gyro: [.sampleRate: UInt32(gyroRate), .range: UInt32(gyroRange)],
                    .ecg: [.sampleRate: UInt32(Self.h10EcgRate)],
                ]
                for kind in enabledKinds {
                    if kind == .hr {
                        settings[.hr] = (nil, 1)
                        stats[.hr, default: StreamStats()].fs = 1
                        continue
                    }
                    guard let a = avail[kind] else { continue }
                    log("\(kind.label) допускает: \(a)")
                    let s = try choose(a, want: want[kind] ?? [:], label: kind.label)
                    let fs = Int(s.settings[.sampleRate]?.first ?? 0)
                    settings[kind] = (s, fs)
                    stats[kind, default: StreamStats()].fs = fs
                }
            }
            guard generation == connGeneration, isRecording, conn == .connected else { return }
            for kind in kinds where running[kind] == nil {
                guard let s = settings[kind] else { continue }
                launch(kind, id, s.setting, fs: s.fs)
                log("\(kind.label): поток запущен" + (kind == .hr ? "" : ", \(s.fs) Гц"))
                let details = "\(kind.prefix) " + (s.setting.map { "\($0)" } ?? "hr service")
                Task { await writer?.event("stream_start", details: details) }
            }
        } catch {
            guard generation == connGeneration, isRecording, conn == .connected else { return }
            startFailures += 1
            log("Не удалось запустить потоки (попытка \(startFailures)): \(error)")
            // у H10 так выглядит режим обновления прошивки: виден только сервис файлов, потоков и пульса нет
            if "\(error)".contains("notificationNotEnabled"), !ready.contains(.feature_hr),
               !api.isFeatureReady(id, feature: .feature_hr) {
                problem = role == .h10
                    ? "H10 подключён, но не отдаёт ЭКГ и пульс — похоже, он в режиме обновления прошивки (обновление когда-то прервалось). Нужна перепрошивка."
                    : "Датчик подключён, но не отдаёт потоки данных."
            }
            if startFailures >= 3 { forceReconnect("потоки не запускаются") }
            // сразу после подключения SDK ещё включает уведомления канала данных — повторить скоро
            else { scheduleStart(after: "\(error)".contains("notificationNotEnabled") ? 3 : 10) }
        }
    }

    /// Берёт запрошенное значение, если датчик его допускает; иначе максимальное, с записью в журнал.
    private func choose(_ avail: PolarSensorSetting,
                        want: [PolarSensorSetting.SettingType: UInt32],
                        label: String) throws -> PolarSensorSetting {
        var pick: [PolarSensorSetting.SettingType: UInt32] = [:]
        for (type, values) in avail.settings {
            if let w = want[type] {
                if values.contains(w) {
                    pick[type] = w
                } else if let m = values.max() {
                    pick[type] = m
                    log("\(label): \(type)=\(w) недоступно, беру \(m) (есть \(values.sorted()))")
                }
            } else if let m = values.max() {
                pick[type] = m
            }
        }
        return try PolarSensorSetting(pick)
    }

    private func launch(_ kind: StreamKind, _ id: String, _ s: PolarSensorSetting?, fs: Int) {
        let token = UUID()
        startedAt[kind] = Date()
        let task = Task {
            await runStream(kind, id, s, fs: fs)
            if running[kind]?.token == token { running[kind] = nil }
        }
        running[kind] = Running(token: token, task: task)
    }

    private func runStream(_ kind: StreamKind, _ id: String, _ s: PolarSensorSetting?, fs: Int) async {
        var first = true
        do {
            switch kind {
            case .ppg:
                guard let s else { return }
                for try await data in api.startPpgStreaming(id, settings: s) {
                    let now = RecordingWriter.nowNs()
                    // Verity: кадр типа 0 → [ppg0, ppg1, ppg2, ambient]; пишутся все каналы как есть
                    let samples = data.samples.map { ($0.timeStamp, $0.channelSamples) }
                    notePpgLayout(data.type, channels: samples.first?.1.count ?? 0)
                    await received(.ppg, samples, fs: fs, phoneNs: now, first: first)
                    first = false
                }
            case .acc:
                guard let s else { return }
                for try await data in api.startAccStreaming(id, settings: s) {
                    let now = RecordingWriter.nowNs()
                    await received(.acc, data.map { ($0.timeStamp, [$0.x, $0.y, $0.z]) }, fs: fs, phoneNs: now, first: first)
                    first = false
                }
            case .gyro:
                guard let s else { return }
                for try await data in api.startGyroStreaming(id, settings: s) {
                    let now = RecordingWriter.nowNs()
                    let samples = data.map { ($0.timeStamp, [Self.milli($0.x), Self.milli($0.y), Self.milli($0.z)]) }
                    await received(.gyro, samples, fs: fs, phoneNs: now, first: first)
                    first = false
                }
            case .ecg:
                guard let s else { return }
                for try await data in api.startEcgStreaming(id, settings: s) {
                    let now = RecordingWriter.nowNs()
                    await received(.ecg, data.map { ($0.timeStamp, [$0.voltage]) }, fs: fs, phoneNs: now, first: first)
                    first = false
                }
            case .hr:
                for try await data in api.startHrStreaming(id) {
                    let now = RecordingWriter.nowNs()
                    for n in data {   // обычно одно уведомление
                        let contact: Int32 = n.contactStatusSupported ? (n.contactStatus ? 1 : 0) : -1
                        let rrs = n.rrAvailable && !n.rrsMs.isEmpty ? n.rrsMs : [0]
                        let samples = rrs.map { (UInt64(now), [Int32(n.hr), Int32(clamping: $0), contact]) }
                        hr = HrStatus(bpm: Int(n.hr), rrMs: n.rrAvailable ? n.rrsMs.last : hr?.rrMs,
                                      contact: n.contactStatusSupported ? n.contactStatus : nil, at: Date())
                        await received(.hr, samples, fs: fs, phoneNs: now, first: first)
                        first = false
                    }
                }
            }
            if !Task.isCancelled { streamEnded(kind, "поток закрылся", gotData: !first) }
        } catch {
            if !Task.isCancelled { streamEnded(kind, "поток прерван — \(error)", gotData: !first) }
        }
    }

    /// SDK отдаёт гироскоп в °/с (float) — пишем целыми милли-градусами/с. Шаг датчика не меньше
    /// 7.6 мград/с (16 бит на ±250 °/с), так что точность не теряется, а формат остаётся целочисленным.
    private static func milli(_ v: Float) -> Int32 {
        guard v.isFinite else { return Int32.min }
        return Int32(min(max(Double(v) * 1000, -2_000_000_000), 2_000_000_000).rounded())
    }

    private func received(_ kind: StreamKind, _ samples: [(UInt64, [Int32])], fs: Int,
                          phoneNs: Int64, first: Bool) async {
        guard !samples.isEmpty else { return }
        let now = Date()
        stats[kind, default: StreamStats()].count += samples.count
        stats[kind]?.last = now
        rateHistory[kind, default: []].append((now, stats[kind]?.count ?? 0))
        if let n = rateHistory[kind]?.count, n > 400 { rateHistory[kind]?.removeFirst(n - 300) }   // если таймер стоял
        if previewOn {
            if kind == .ppg { preview.add(samples, fs: fs, target: 25) }
            if kind == .ecg { preview.add(samples, fs: fs, target: fs) }
        }
        startFailures = 0
        fruitlessReconnects = 0
        problem = nil
        streamFailures[kind] = nil
        if first, kind != .hr, let since = pausedSince, now.timeIntervalSince(since) > 60 {
            pausedSince = nil
            log(role == .verity ? "Данные снова идут — зарядка закончилась" : "Данные снова идут — пояс надет")
        }
        if pausedSince == nil, kind != .hr { armNoDataAlarm() }
        if let err = await writer?.append(kind, nominalRate: fs, samples: samples, phoneNs: phoneNs,
                                          flags: first ? RecordingWriter.flagStreamStart : 0) {
            setWriteError(err)
        }
    }

    private func notePpgLayout(_ type: PpgDataType, channels: Int) {
        guard !ppgTypesSeen.contains(type) else { return }
        ppgTypesSeen.insert(type)
        let text = type == .ppg3_ambient1 ? "3 PPG + ambient" : "\(type), каналов \(channels)"
        ppgLayout = (ppgLayout.map { $0 + "; " } ?? "") + text
        log("PPG: кадры \(text)")
        Task { await writer?.event("ppg_layout", details: "\(type) channels=\(channels)") }
    }

    /// SDK закрывает поток насовсем при любой ошибке разбора кадра. Без перезапуска
    /// этот поток стоял бы до следующего обрыва связи, а связь может держаться сутками.
    private func streamEnded(_ kind: StreamKind, _ why: String, gotData: Bool) {
        log("\(kind.label): \(why)")
        guard isRecording, conn == .connected else { return }   // при обрыве потоки поднимет переподключение
        Task { await writer?.event("stream_end", details: "\(kind.prefix) \(why)") }
        if !gotData {   // датчик отверг запуск — после трёх раз заново согласовать режим и частоты
            streamFailures[kind, default: 0] += 1
            if streamFailures[kind, default: 0] >= 3 {
                if isOptional(kind) {   // из-за гироскопа или пульса не рвать связь, по которой идёт основное
                    unavailable.insert(kind)
                    log("\(kind.label): не стартует трижды — до переподключения пишу без него")
                    return
                }
                forceReconnect("поток \(kind.label) не стартует")
                return
            }
            // Чаще всего это «Already in state»: приложение перезапускалось (переустановка, iOS его выгрузила),
            // а iOS всё это время держала соединение — датчик ведёт измерение от прошлого процесса.
            // Остановить его и запустить заново.
            if let id = deviceId, let type = Self.pmdType(kind) {
                Task {
                    try? await api.stopStreaming(id, type: type)
                    scheduleStart(after: 1)
                }
                return
            }
        }
        scheduleStart(after: 3)   // пауза: SDK сначала шлёт датчику остановку старого потока
    }

    private static func pmdType(_ kind: StreamKind) -> PmdMeasurementType? {
        switch kind { case .ppg: .ppg; case .acc: .acc; case .gyro: .gyro; case .ecg: .ecg; case .hr: nil }
    }

    private static func dataType(_ kind: StreamKind) -> PolarDeviceDataType? {
        switch kind { case .ppg: .ppg; case .acc: .acc; case .gyro: .gyro; case .ecg: .ecg; case .hr: nil }
    }

    private func scheduleStart(after seconds: Double) {
        guard !startScheduled else { return }
        startScheduled = true
        let bg = BackgroundTime("stream-start-\(role.rawValue)")
        Task {
            try? await Task.sleep(for: .seconds(seconds))
            startScheduled = false
            await maybeStartStreams()?.value
            bg.end()
        }
    }

    /// Крайняя мера, если потоки не запускаются: разорвать связь и подключиться заново.
    private func forceReconnect(_ why: String) {
        guard let id = deviceId else { return }
        fruitlessReconnects += 1
        // два переподключения подряд не помогли — дальше раз в 2 минуты, а не каждые полминуты
        let pause: Double = fruitlessReconnects > 2 ? 120 : 3
        log("Переподключаюсь: \(why)" + (pause > 3 ? " (через \(Int(pause)) с)" : ""))
        Task { await writer?.event("force_reconnect", details: why) }
        startFailures = 0
        streamFailures = [:]
        try? api.disconnectFromDevice(id)
        let bg = BackgroundTime("reconnect-\(role.rawValue)")
        Task {
            try? await Task.sleep(for: .seconds(pause))
            connect()
            bg.end()
        }
    }

    private func cancelStreams() {
        running.values.forEach { $0.task.cancel() }
        running = [:]
    }

    /// Раз в 2 секунды: частоты на экране, объём записи, сторож потоков.
    func onTick(dt: TimeInterval, now: Date) {
        for kind in Array(stats.keys) {
            guard var st = stats[kind] else { continue }
            var h = rateHistory[kind, default: []]
            h.removeAll { now.timeIntervalSince($0.0) > 20 }
            rateHistory[kind] = h
            if let first = h.first, let last = h.last, last.0.timeIntervalSince(first.0) >= 4,
               now.timeIntervalSince(last.0) < 5 {
                // отсчёты пачек, пришедших после первой, за время между приходом первой и последней
                st.hz = Double(last.1 - first.1) / last.0.timeIntervalSince(first.0)
            } else if dt > 0.5 {
                st.hz = Double(st.count - st.countAtTick) / dt
            }
            st.countAtTick = st.count
            stats[kind] = st
        }
        if let w = writer {
            Task { sessionBytes = await w.bytesWritten }
        }
        watchdog(now)
    }

    /// Связь есть, а поток не запущен или запущен, но данных нет, — запустить заново.
    /// Пульс H10 не сторожим: без контакта с кожей уведомлений может не быть, это не поломка потока.
    private func watchdog(_ now: Date) {
        guard isRecording, conn == .connected, !starting else { return }
        let wanted = enabledKinds.filter { !unavailable.contains($0) }
        if wanted.contains(where: { running[$0] == nil }), !startScheduled { maybeStartStreams() }
        for kind in wanted where kind != .hr {
            guard running[kind] != nil, let started = startedAt[kind] else { continue }
            let last = max(stats[kind]?.last ?? started, started)
            guard now.timeIntervalSince(last) > Self.stallTimeout else { continue }
            log("\(kind.label): данных нет \(Int(Self.stallTimeout)) с — перезапускаю поток")
            Task { await writer?.event("stream_stall", details: kind.prefix) }
            running[kind]?.task.cancel()
            running[kind] = nil
            scheduleStart(after: 3)
        }
    }

    private func setWriteError(_ text: String) {
        writeError = "\(Date().formatted(date: .omitted, time: .shortened)): \(text)"
        log("Ошибка записи: \(text)")
        notify("storage", "\(role.short): ошибка записи", text)
    }

    // MARK: - уведомления (у каждого датчика свои: «nodata.verity», «nodata.h10», …)

    /// «Будильник мёртвой руки»: уведомление ставится в iOS на 3 минуты вперёд и переставляется,
    /// пока идут данные. Если данные встали по любой причине — обрыв, зависший поток, приложение
    /// выгружено или упало, — iOS покажет его сама, без участия приложения.
    private func armNoDataAlarm(force: Bool = false) {
        let now = Date()
        guard force || now.timeIntervalSince(alarmArmedAt) > 30 else { return }
        alarmArmedAt = now
        let minutes = Int(Self.noDataAlarm / 60)
        if role == .verity {
            notify("nodata", "Verity: нет данных",
                   "Данные с Verity не приходят \(minutes) мин. Проверь: датчик включён, заряжен и рядом, приложение не закрыто смахиванием.",
                   after: Self.noDataAlarm)
        } else {
            notify("nodata", "H10: нет данных",
                   "ЭКГ с H10 не приходит \(minutes) мин. Проверь: пояс надет, электроды влажные, H10 рядом, приложение не закрыто смахиванием.",
                   after: Self.noDataAlarm)
        }
        UNUserNotificationCenter.current().removeDeliveredNotifications(withIdentifiers: [noteId("nodata")])
    }

    private func noteId(_ kind: String) -> String { "\(kind).\(role.rawValue)" }

    private func notify(_ kind: String, _ title: String, _ body: String, after seconds: TimeInterval? = nil) {
        hub.notify(noteId(kind), title, body, after: seconds)
    }

    private func disarmAlarms() {
        let ids = ["nodata", "battery", "storage"].map(noteId)
        UNUserNotificationCenter.current().removePendingNotificationRequests(withIdentifiers: ids)
        UNUserNotificationCenter.current().removeDeliveredNotifications(withIdentifiers: ids)
    }

    // MARK: - события датчика (приходят от PolarController по deviceId)

    func handleConnecting() {
        if conn == .disconnected { setConn(.connecting) }
    }

    func handleConnected(_ info: PolarDeviceInfo) {
        setConn(.connected)
        connectedAt = Date()
        connGeneration += 1
        if deviceName == nil { deviceName = info.name }
        log("Подключён: \(info.name)")
        if isRecording { Task { await writer?.event("connected") } }
        maybeStartStreams()
    }

    func handleDisconnected(reason: String) {
        setConn(.disconnected)
        connectedAt = .distantFuture
        connGeneration += 1
        ready.removeAll()
        cancelStreams()
        settings = [:]
        unavailable = []
        sdkModeOn = nil
        log("Связь потеряна (\(reason))")
        guard isRecording else { return }
        disconnects += 1
        Task {
            await writer?.event("disconnected", details: reason)
            await writer?.flush()
        }
        // SDK переподключается сам (automaticReconnection). Если связь не вернётся,
        // через 3 минуты после последней пачки сработает уже взведённое уведомление.
    }

    func featureReady(_ feature: PolarBleSdkFeature) {
        guard !ready.contains(feature) else { return }
        ready.insert(feature)
        log("SDK: готово \(feature)")
        maybeStartStreams()
    }

    func batteryChanged(_ level: Int) {
        let changed = level != battery
        battery = level
        guard isRecording, changed else { return }
        Task { await writer?.event("battery", details: "\(level)") }
        if level > 30 { lowBatteryWarned = false }
        if level <= 15, !lowBatteryWarned {
            lowBatteryWarned = true
            log("Заряд датчика \(level) %")
            if role == .verity {
                notify("battery", "Заряд Verity \(level) %",
                       "Скоро датчик выключится. Поставь его заряжаться и нажми «\(pauseStartMark)».")
            } else {
                notify("battery", "Батарейка H10: \(level) %",
                       "Скоро H10 выключится. Замени батарейку CR2025 в H10.")
            }
        }
    }

    /// Сведения об устройстве. Версия прошивки — Software Revision (2A28), как в примере Polar;
    /// в Firmware Revision (2A26) у Verity лежит другое («0.1.5»).
    func disReceived(_ key: String, _ value: String) {
        let names = ["2A24": "модель", "2A25": "серийный номер", "2A26": "Firmware Revision",
                     "2A27": "железо", "2A28": "прошивка", "2A29": "производитель"]
        guard let name = names[key], deviceInfo[key] != value else { return }   // 2A23 — двоичный System ID
        deviceInfo[key] = value
        log("Датчик, \(name): \(value)")
        if key == "2A28" { firmware = value }
    }

    func chargingChanged(_ state: String, charging: Bool) {
        guard state != lastChargeState else { return }
        lastChargeState = state
        log("Статус зарядки: \(state)")
        guard isRecording else { return }
        Task { await writer?.event("charge_state", details: state) }
        if charging { beginPause() }
    }
}
