import Foundation
import SwiftUI
import UIKit
import Combine
import CoreBluetooth
@preconcurrency import UserNotifications
@preconcurrency import PolarBleSdk

struct FoundDevice: Identifiable, Hashable {
    let id: String
    let name: String
    let rssi: Int
}

/// Общее для обоих датчиков: SDK Polar (одно BLE-подключение на приложение), поиск, раздача событий
/// SDK нужному датчику, общие отметки, журнал, место на диске. Всё про конкретный датчик — в DeviceLink.
@MainActor
final class PolarController: ObservableObject {
    /// Отметки для всех идущих записей сразу (у каждого датчика ещё и свои — DeviceLink.deviceMarks).
    static let marks = ["Сон", "Подъём", "Тренировка", "Душ", "Синхро-стук"]

    private(set) var api: PolarBleApi!
    private(set) var verity: DeviceLink!
    private(set) var h10: DeviceLink!
    var links: [DeviceLink] { [verity, h10] }

    @Published private(set) var found: [FoundDevice] = []
    @Published private(set) var scanning = false
    @Published private(set) var freeBytes: Int64?
    @Published private(set) var notificationsAllowed: Bool?
    @Published private(set) var logLines: [String] = []
    @Published private(set) var lastMark: String?
    @Published private(set) var anyRecording = false
    /// Папка текущей записи в Recordings (rec_20261030_230500); nil — ни один датчик не пишет.
    @Published private(set) var currentFolder: String?

    private var scanTask: Task<Void, Never>?
    private var scanGeneration = 0
    private var tick: Timer?
    private var prevTick = Date()
    private var lowSpaceWarned = false
    private var lastDiskCheck = Date.distantPast
    private var probe: BleProbe?

    /// Аргументы проверки с Mac (-vlTest "…"); пусто при обычном запуске с экрана.
    private static var testSpec: String? {
        let args = ProcessInfo.processInfo.arguments
        guard let i = args.firstIndex(of: "-vlTest"), i + 1 < args.count else { return nil }
        return args[i + 1]
    }

    init() {
        var features: Set<PolarBleSdkFeature> = [.feature_polar_online_streaming, .feature_polar_sdk_mode, .feature_hr,
                                                 .feature_battery_info, .feature_device_info]
        // файловый сервис Polar (FEEE) — только для обновления прошивки и только по команде с Mac
        if Self.testSpec?.contains("fw") == true { features.insert(.feature_polar_firmware_update) }
        // restoreIdentifier: iOS сможет поднять приложение в фоне по событию от датчика
        api = PolarBleApiDefaultImpl.polarImplementation(
            DispatchQueue.main,
            features: features,
            restoreIdentifier: "VerityLoggerCentral")
        verity = DeviceLink(role: .verity, hub: self)
        h10 = DeviceLink(role: .h10, hub: self)
        api.observer = self
        api.deviceInfoObserver = self
        api.deviceFeaturesObserver = self
        api.powerStateObserver = self
        api.logger = self                  // журнал SDK — в Documents/sdk_log.txt
        api.automaticReconnection = true

        // уведомления версии с одним датчиком: если она стояла посреди записи, её «нет данных»
        // сработал бы ложно — теперь у каждого датчика свои (nodata.verity, nodata.h10)
        UNUserNotificationCenter.current().removePendingNotificationRequests(withIdentifiers: ["nodata", "battery", "storage"])

        tick = Timer.scheduledTimer(withTimeInterval: 2, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.onTick() }
        }
        anyRecording = links.contains { $0.isRecording }
        currentFolder = anyRecording ? UserDefaults.standard.string(forKey: "recordingFolder") : nil
        refreshDisk()
        refreshNotificationStatus()
        for link in links { link.resume() }
        runTestScript()
    }

    // MARK: - журнал

    func log(_ s: String) {
        AppLog.shared.write(s)
        let t = Date().formatted(date: .omitted, time: .standard)
        logLines.insert("\(t)  \(s)", at: 0)
        if logLines.count > 120 { logLines.removeLast() }
    }

    // MARK: - поиск

    func scan() {
        scanTask?.cancel()
        found = []
        scanning = true
        scanGeneration += 1
        let generation = scanGeneration
        scanTask = Task {
            do {
                for try await info in api.searchForDevice(withNameContaining: "Polar") {
                    if !found.contains(where: { $0.id == info.deviceId }) {
                        found.append(FoundDevice(id: info.deviceId, name: info.name, rssi: info.rssi))
                    }
                }
            } catch {
                if !Task.isCancelled { log("Поиск: \(error.localizedDescription)") }
            }
        }
        Task {
            try? await Task.sleep(for: .seconds(15))
            if generation == scanGeneration { stopScan() }
        }
    }

    func stopScan() {
        scanTask?.cancel()
        scanTask = nil
        scanning = false
    }

    /// Датчик уже выбран для другой роли — второй раз его не взять.
    func owner(of id: String) -> DeviceLink? { links.first { $0.deviceId == id } }

    func select(_ d: FoundDevice, for link: DeviceLink) {
        stopScan()
        if let other = owner(of: d.id), other !== link {
            log("\(d.name) уже выбран как \(other.role.title)")
            return
        }
        link.select(d)
    }

    // MARK: - папка записи

    /// Одна запись — одна папка: Recordings/rec_<время начала>/Verity и …/H10. Датчик, который начинает
    /// писать, пока другой уже пишет, попадает в ту же папку; когда остановлены оба — запись закончена.
    func recordingFolder(startingAt start: Date) -> String {
        if let f = currentFolder, links.contains(where: { $0.isRecording }) { return f }
        let fmt = DateFormatter()
        fmt.locale = Locale(identifier: "en_US_POSIX")
        fmt.dateFormat = "yyyyMMdd_HHmmss"
        var name = "rec_" + fmt.string(from: start)
        var n = 2
        while FileManager.default.fileExists(atPath: Paths.recordings.appendingPathComponent(name).path) {
            name = "rec_" + fmt.string(from: start) + "_\(n)"     // та же секунда — не смешивать записи
            n += 1
        }
        currentFolder = name
        UserDefaults.standard.set(name, forKey: "recordingFolder")
        return name
    }

    // MARK: - запись обоих датчиков одной кнопкой

    /// Оба датчика выбраны, и хотя бы один ещё не пишет.
    var canStartAll: Bool { links.allSatisfy { $0.deviceId != nil } && links.contains { !$0.isRecording } }

    /// Начать запись всех выбранных датчиков сразу, с одним моментом начала в имени папок.
    func startAll() {
        let start = Date()
        let idle = links.filter { $0.deviceId != nil && !$0.isRecording }
        guard !idle.isEmpty else { return }
        log("Запись одной кнопкой: " + idle.map { $0.role.short }.joined(separator: " + "))
        for link in idle { link.startRecording(at: start) }
    }

    // MARK: - общие отметки

    func markAll(_ label: String) {
        let active = links.filter { $0.isRecording }
        guard !active.isEmpty else { return }
        lastMark = "\(label) — \(Date().formatted(date: .omitted, time: .standard))"
        for link in active { link.mark(label) }
    }

    // MARK: - состояние записи, диск, уведомления

    func recordingStarted() {
        anyRecording = true
        lowSpaceWarned = false
        refreshDisk()
    }

    func recordingStopped() {
        anyRecording = links.contains { $0.isRecording }
        if !anyRecording {           // оба остановлены — запись закончена, следующая начнётся в новой папке
            currentFolder = nil
            UserDefaults.standard.removeObject(forKey: "recordingFolder")
        }
    }

    /// Сколько байт в сутки пишут идущие записи (если записи нет — выбранные датчики).
    var bytesPerDay: Double {
        let active = links.filter { $0.isRecording }
        let pick = active.isEmpty ? links.filter { $0.deviceId != nil } : active
        return pick.reduce(0) { $0 + $1.bytesPerDay }
    }

    func scenePhaseChanged(_ phase: ScenePhase) {
        for link in links { link.scenePhaseChanged(phase) }
        if phase == .active { refreshDisk(); refreshNotificationStatus() }
    }

    private func onTick() {
        let now = Date()
        let dt = now.timeIntervalSince(prevTick)
        prevTick = now
        for link in links { link.onTick(dt: dt, now: now) }
        if now.timeIntervalSince(lastDiskCheck) > 60 { refreshDisk() }
        checkCommandFile()
    }

    private func refreshDisk() {
        lastDiskCheck = Date()
        freeBytes = Paths.freeBytes()
        guard anyRecording, let free = freeBytes else { return }
        if free < 1_000_000_000, !lowSpaceWarned {
            lowSpaceWarned = true
            let left = ByteCountFormatter.string(fromByteCount: free, countStyle: .file)
            log("Мало места на iPhone: \(left)")
            notify("space", "Мало места на iPhone", "Осталось \(left). Освободи место, иначе запись остановится.")
        }
    }

    func notify(_ id: String, _ title: String, _ body: String, after seconds: TimeInterval? = nil) {
        let c = UNMutableNotificationContent()
        c.title = title
        c.body = body
        c.sound = .default
        let trigger = seconds.map { UNTimeIntervalNotificationTrigger(timeInterval: $0, repeats: false) }
        // запрос с тем же id заменяет ещё не сработавший
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: id, content: c, trigger: trigger))
    }

    func setNotificationsAllowed(_ ok: Bool) { notificationsAllowed = ok }

    private func refreshNotificationStatus() {
        Task {
            let s = await UNUserNotificationCenter.current().notificationSettings()
            switch s.authorizationStatus {
            case .notDetermined: notificationsAllowed = nil
            case .denied: notificationsAllowed = false
            default: notificationsAllowed = true
            }
        }
    }

    // MARK: - проверка с Mac без касаний экрана

    /// Запуск через devicectl с аргументом, например:
    ///   xcrun devicectl device process launch --device <UDID> com.osh1.veritylogger -vlTest "select:h10,start:h10"
    /// Команды: select:<verity|h10> — найти и выбрать датчик этого типа; start:<…>, stop:<…> — запись;
    /// startall:both — запись обоих одной кнопкой; mark:<текст> — общая отметка; tab:<verity|h10|marks> — вкладка;
    /// wait:<секунды>; disconnect:<…>, connect:<…> — разорвать / восстановить связь; diag:<часть имени> — диагностика эфира и сервисов без SDK (BleProbe);
    /// hrbc:<секунды> — пульс из рекламных пакетов Polar (без подключения);
    /// fwcheck:<…> — спросить у датчика версию и у сервера Polar, есть ли прошивка новее (ничего не пишет);
    /// fwupdate:<…> — обновить прошивку (с -vlFwUrl <адрес zip> — из этого пакета, иначе — последнюю с сервера Polar);
    /// fwmanual:<…> — то же по шагам из файлов Documents/fw/ (повтор «подготовки» при TRY_AGAIN;
    ///   -vlFwOnly <имя> — записать только этот файл);
    /// restart:<…> — перезапустить датчик.
    /// Обычный запуск с экрана аргументов не передаёт — тогда ничего не происходит.
    private func runTestScript() {
        guard let spec = Self.testSpec else { return }
        runSteps(spec)
    }

    /// Те же команды без перезапуска приложения: файл Documents/vl_command.txt (кладётся с Mac через devicectl).
    /// Перезапуск ненадёжен: iOS сама поднимает приложение по событию Bluetooth раньше, чем devicectl передаст
    /// аргументы. Обновление прошивки так не запустить — только аргументами при запуске.
    private func checkCommandFile() {
        let url = Paths.documents.appendingPathComponent("vl_command.txt")
        guard FileManager.default.fileExists(atPath: url.path) else { return }
        let text = (try? String(contentsOf: url, encoding: .utf8)) ?? ""
        try? FileManager.default.removeItem(at: url)
        let spec = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !spec.isEmpty else { return }
        // из файла — только безобидные команды; разрыв связи, перезапуск датчика, диагностика и прошивка —
        // только аргументами при запуске с Mac
        let allowed: Set<String> = ["select", "start", "stop", "startall", "mark", "tab", "wait", "connect"]
        let verbs = spec.split(separator: ",").map { $0.split(separator: ":").first.map { String($0).trimmingCharacters(in: .whitespaces) } ?? "" }
        guard verbs.allSatisfy({ allowed.contains($0) }) else {
            log("Проверка с Mac: команда из файла отклонена — \(spec)")
            return
        }
        runSteps(spec)
    }

    private func runSteps(_ spec: String) {
        let steps = spec.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        log("Проверка с Mac: \(steps.joined(separator: ", "))")
        Task {
            for step in steps {
                let parts = step.split(separator: ":").map(String.init)
                guard parts.count == 2 else { continue }
                let link = parts[1].hasPrefix("h10") ? h10! : verity!
                switch parts[0] {
                case "select":
                    scan()
                    var picked: FoundDevice?
                    for _ in 0..<60 {
                        picked = found.filter { link.role.matches($0.name) && owner(of: $0.id).map { $0 === link } ?? true }
                            .max { $0.rssi < $1.rssi }
                        if picked != nil { break }
                        try? await Task.sleep(for: .milliseconds(500))
                    }
                    if let d = picked { select(d, for: link) } else { stopScan(); log("Проверка с Mac: \(link.role.title) не найден") }
                case "start":
                    for _ in 0..<60 where link.deviceId == nil { try? await Task.sleep(for: .milliseconds(500)) }
                    if !link.isRecording { link.startRecording() }
                case "stop":
                    link.stopRecording()
                case "startall":                              // как кнопка «Начать запись обоих датчиков»
                    startAll()
                case "mark":                                  // mark:<текст> — общая отметка во все идущие записи
                    markAll(parts[1])
                case "tab":                                   // открыть вкладку: tab:verity, tab:h10, tab:marks
                    UserDefaults.standard.set(parts[1], forKey: "selectedTab")
                case "fwcheck":
                    await firmwareCheck(link)
                case "fwupdate":
                    await firmwareUpdate(link)
                case "fwmanual":
                    await firmwareManual(link)
                case "restart":
                    if let id = link.deviceId {
                        log("\(link.role.short) · Проверка с Mac: перезапускаю датчик")
                        do { try await api.doRestart(id) }
                        catch { log("\(link.role.short) · перезапуск: \(error)") }
                    }
                case "disconnect":
                    link.disconnectForTest()
                case "connect":
                    link.connect()
                case "wait":
                    try? await Task.sleep(for: .seconds(Double(parts[1]) ?? 1))
                case "diag":
                    probe = BleProbe(nameFilter: parts[1]) { self.log($0) }
                    try? await Task.sleep(for: .seconds(42))
                    probe = nil
                case "hrbc":
                    let seconds = Double(parts[1]) ?? 15
                    var shown = [String: Int]()
                    let listen = Task {
                        do {
                            for try await b in api.startListenForPolarHrBroadcasts(nil) {
                                let n = shown[b.deviceInfo.deviceId, default: 0]
                                shown[b.deviceInfo.deviceId] = n + 1
                                if n < 5 { log("Пульс в эфире: \(b.deviceInfo.name) hr=\(b.hr) батарея ок=\(b.batteryStatus)") }
                            }
                        } catch {
                            log("Пульс в эфире: \(error)")
                        }
                    }
                    try? await Task.sleep(for: .seconds(seconds))
                    listen.cancel()
                    log("Пульс в эфире: за \(Int(seconds)) с — " + (shown.isEmpty ? "ни одного пакета"
                        : shown.map { "\($0.key): \($0.value)" }.joined(separator: ", ")))
                default:
                    log("Проверка с Mac: непонятный шаг \(step)")
                }
            }
        }
    }
}

// MARK: - обновление прошивки (только по команде с Mac)

extension PolarController {
    /// Только чтение: версия из датчика (файл /DEVICE.BPB) и ответ сервера Polar.
    func firmwareCheck(_ link: DeviceLink) async {
        guard let id = link.deviceId else { log("Прошивка: датчик не выбран"); return }
        // ждём, пока SDK подключит файловый сервис датчика
        for _ in 0..<60 where !api.isFeatureReady(id, feature: .feature_polar_firmware_update) {
            try? await Task.sleep(for: .milliseconds(500))
        }
        log("\(link.role.short) · Прошивка: файловый сервис готов — \(api.isFeatureReady(id, feature: .feature_polar_firmware_update))")
        // у SDK запрос к серверу при ответе 4xx не завершается никогда — ограничиваем минутой
        let check = Task {
            do {
                for try await st in api.checkFirmwareUpdate(id) { log("\(link.role.short) · Прошивка, проверка: \(st)") }
            } catch {
                log("\(link.role.short) · Прошивка, проверка: ошибка \(error)")
            }
        }
        let timeout = Task { try? await Task.sleep(for: .seconds(60)); check.cancel() }
        await check.value
        timeout.cancel()
    }

    /// Обновление прошивки средствами Polar SDK: пакет с сервера Polar (или из -vlFwUrl), перевод датчика
    /// в режим обновления, запись файлов (SYSUPDAT.IMG — последним), ожидание перезагрузки.
    func firmwareUpdate(_ link: DeviceLink) async {
        guard let id = link.deviceId else { log("Прошивка: датчик не выбран"); return }
        if link.isRecording {   // своя запись не должна перезапускать потоки и рвать связь посреди прошивки
            link.stopRecording()
            try? await Task.sleep(for: .seconds(3))
        }
        for _ in 0..<60 where !api.isFeatureReady(id, feature: .feature_polar_firmware_update) {
            try? await Task.sleep(for: .milliseconds(500))
        }
        let args = ProcessInfo.processInfo.arguments
        let url = args.firstIndex(of: "-vlFwUrl").flatMap { $0 + 1 < args.count ? URL(string: args[$0 + 1]) : nil }
        log("\(link.role.short) · Прошивка: начинаю обновление" + (url.map { " из \($0.absoluteString)" } ?? " (последняя с сервера Polar)"))
        UIApplication.shared.isIdleTimerDisabled = true      // экран не гаснет, пока идёт запись прошивки
        defer { UIApplication.shared.isIdleTimerDisabled = false }
        link.setFirmwareStatus("начинаю")
        let stream = url.map { api.updateFirmware(id, fromFirmwareURL: $0) } ?? api.updateFirmware(id)
        var lastPercent = -10
        do {
            for try await st in stream {
                let text = "\(st)"
                // процент записи — в журнал не чаще чем через 10 %, на экран — всегда
                if case .writingFwUpdatePackage(let details) = st,
                   let p = details.range(of: #"\((\d+)%\)"#, options: .regularExpression).flatMap({ Int(details[$0].dropFirst().dropLast(2)) }) {
                    if p - lastPercent >= 10 || p == 100 { lastPercent = p; log("\(link.role.short) · Прошивка: \(text)") }
                } else {
                    log("\(link.role.short) · Прошивка: \(text)")
                }
                link.setFirmwareStatus(text)
            }
            log("\(link.role.short) · Прошивка: поток статусов закончился")
        } catch {
            log("\(link.role.short) · Прошивка: ошибка — \(error)")
            link.setFirmwareStatus("ошибка: \(error)")
        }
    }
}

extension PolarController {
    /// Сессия датчика внутри SDK: у слушателя Bluetooth (публичный класс) — по deviceId.
    /// Нужна только для прошивки по шагам: SDK не повторяет «подготовку», если датчик ответил TRY_AGAIN.
    func sdkSession(_ id: String) async -> BleDeviceSession? {
        let impl: PolarBleApi = api            // api — неявно развёрнутый Optional; Mirror нужен сам объект
        var listener: CBDeviceListenerImpl?
        var labels: [String] = []
        var mirror: Mirror? = Mirror(reflecting: impl)
        while let m = mirror, listener == nil {
            for child in m.children {
                labels.append(child.label ?? "?")
                if child.label == "listener" { listener = child.value as? CBDeviceListenerImpl }
            }
            mirror = m.superclassMirror
        }
        guard let listener else {
            log("Прошивка: не нашёл слушателя Bluetooth в SDK (\(type(of: impl)): \(labels.prefix(20).joined(separator: ", ")))")
            return nil
        }
        return await withCheckedContinuation { (cont: CheckedContinuation<BleDeviceSession?, Never>) in
            var finished = false
            var token: AnyCancellable?
            token = listener.search(nil, identifiers: nil, fetchKnownDevices: true)
                .first(where: { $0.advertisementContent.polarDeviceIdUntouched == id })
                .timeout(.seconds(10), scheduler: DispatchQueue.main)
                .sink(receiveCompletion: { _ in
                    if !finished { finished = true; cont.resume(returning: nil) }
                    token?.cancel()
                }, receiveValue: { session in
                    if !finished { finished = true; cont.resume(returning: session) }
                })
            _ = token
        }
    }

    /// Прошивка по шагам, как в Polar SDK (updateFirmwareAsync), но: без повторного сброса (датчик уже в режиме
    /// обновления) и с повтором «подготовки» (запрос 12), пока датчик отвечает TRY_AGAIN (код 2).
    /// Файлы — Documents/fw/<имя>, порядок как у SDK: SYSUPDAT.IMG — последним.
    func firmwareManual(_ link: DeviceLink) async {
        let tag = "\(link.role.short) · Прошивка по шагам"
        guard let id = link.deviceId else { log("\(tag): датчик не выбран"); return }
        if link.isRecording { link.stopRecording(); try? await Task.sleep(for: .seconds(3)) }
        let dir = Paths.documents.appendingPathComponent("fw", isDirectory: true)
        let args = ProcessInfo.processInfo.arguments
        let only = args.firstIndex(of: "-vlFwOnly").flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil }
        let names = ((try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? [])
            .filter { $0.uppercased().hasSuffix(".IMG") && (only == nil || $0 == only) }
            .sorted { a, b in a.contains("SYSUPDAT") ? false : (b.contains("SYSUPDAT") ? true : a < b) }
        let files = names.compactMap { n in (try? Data(contentsOf: dir.appendingPathComponent(n))).map { (n, $0) } }
        guard !files.isEmpty, files.count == names.count else { log("\(tag): нет файлов в Documents/fw"); return }
        log("\(tag): файлы " + files.map { "\($0.0) \($0.1.count) байт" }.joined(separator: ", "))
        for _ in 0..<60 where !api.isFeatureReady(id, feature: .feature_polar_firmware_update) {
            try? await Task.sleep(for: .milliseconds(500))
        }
        guard let session = await sdkSession(id),
              let client = session.fetchGattClient(BlePsFtpClient.PSFTP_SERVICE) as? BlePsFtpClient else {
            log("\(tag): нет файлового сервиса у датчика")
            return
        }
        UIApplication.shared.isIdleTimerDisabled = true
        defer { UIApplication.shared.isIdleTimerDisabled = false }
        link.setFirmwareStatus("начинаю запись по шагам")
        do {
            // сразу после (пере)подключения уведомления файлового сервиса могут быть ещё не включены
            // (а у сопряжённого датчика — сначала идёт шифрование): повторять до минуты
            var started = false
            for attempt in 1...30 where !started {
                do {
                    try await api.sendInitializationAndStartSyncNotifications(identifier: id)
                    started = true
                } catch {
                    if attempt == 1 || attempt % 5 == 0 { log("\(tag): сеанс пока не начинается (\(error)), попытка \(attempt)") }
                    if attempt == 30 { throw error }
                    try? await Task.sleep(for: .seconds(2))
                }
            }
            log("\(tag): сеанс синхронизации начат")
            for (name, data) in files {
                // 1. подготовка: датчик может ответить TRY_AGAIN, пока готовится (стирает память)
                var attempt = 0
                while true {
                    attempt += 1
                    do {
                        _ = try await client.query(12, parameters: nil)     // PREPARE_FIRMWARE_UPDATE
                        log("\(tag): \(name) — подготовка принята (попытка \(attempt))")
                        break
                    } catch {
                        let e = error as NSError
                        if e.code == 2, attempt < 90 {
                            if attempt == 1 || attempt % 10 == 0 { log("\(tag): \(name) — датчик просит подождать (TRY_AGAIN), попытка \(attempt)") }
                            link.setFirmwareStatus("\(name): датчик готовится, попытка \(attempt)")
                            try? await Task.sleep(for: .seconds(2))
                            continue
                        }
                        throw error
                    }
                }
                // 2. запись: заголовок PbPFtpOperation { command = PUT (1), path = "/<имя>" }
                let path = Array("/\(name)".utf8)
                var header = Data([0x08, 0x01, 0x12, UInt8(path.count)])
                header.append(contentsOf: path)
                var lastLogged = -10
                for try await written in client.write(header as NSData, data: InputStream(data: data)) {
                    let p = Int(written) * 100 / max(data.count, 1)
                    link.setFirmwareStatus("\(name): \(p) % (\(written) из \(data.count) байт)")
                    if p - lastLogged >= 10 { lastLogged = p; log("\(tag): \(name) — \(p) %") }
                }
                log("\(tag): \(name) записан")
            }
            // 3. после SYSUPDAT.IMG датчик перезагружается и ставит прошивку
            link.setFirmwareStatus("датчик ставит прошивку и перезагружается…")
            log("\(tag): файлы записаны, жду перезагрузки датчика")
            try? await Task.sleep(for: .seconds(10))
            let deadline = Date().addingTimeInterval(6 * 60)
            while Date() < deadline {
                if link.conn == .connected, api.isFeatureReady(id, feature: .feature_polar_firmware_update) { break }
                try? await Task.sleep(for: .seconds(1))
            }
            log("\(tag): после перезагрузки связь \(link.conn.rawValue)")
            do { try await api.setLocalTime(id, time: Date(), zone: TimeZone.current); log("\(tag): время датчика выставлено") }
            catch { log("\(tag): время датчика — \(error)") }
            do { try await api.sendTerminateAndStopSyncNotifications(identifier: id); log("\(tag): сеанс синхронизации закрыт") }
            catch { log("\(tag): закрытие сеанса — \(error)") }
            link.setFirmwareStatus("готово — проверь, есть ли ЭКГ")
            log("\(tag): готово")
        } catch {
            log("\(tag): ошибка — \(error)")
            link.setFirmwareStatus("ошибка: \(error)")
        }
    }
}

// MARK: - наблюдатели SDK
//
// SDK 8.x зовёт наблюдателей с разных потоков: часть событий — с главной очереди, часть — из своих
// Task'ов на общем пуле (например, batteryChargingStatusReceived из setupDevice). MainActor.assumeIsolated
// там роняет приложение, поэтому каждое событие переносится на главную очередь — в том порядке, в каком пришло,
// и отдаётся тому датчику, чей это deviceId.

private extension PolarController {
    nonisolated func onMain(_ id: String, _ body: @escaping @MainActor @Sendable (DeviceLink) -> Void) {
        DispatchQueue.main.async {
            MainActor.assumeIsolated {
                if let link = self.owner(of: id) { body(link) }
            }
        }
    }
}

extension PolarController: PolarBleApiObserver {
    nonisolated func deviceConnecting(_ identifier: PolarDeviceInfo) {
        onMain(identifier.deviceId) { $0.handleConnecting() }
    }

    nonisolated func deviceConnected(_ identifier: PolarDeviceInfo) {
        onMain(identifier.deviceId) { $0.handleConnected(identifier) }
    }

    // SDK вызывает при обрыве ОБА варианта deviceDisconnected; обрабатываем только этот
    nonisolated func deviceDisconnected(_ identifier: PolarDeviceInfo, info: PolarBleDisconnectInfo) {
        let reason = "\(info.reason)"
        onMain(identifier.deviceId) { $0.handleDisconnected(reason: reason) }
    }
}

extension PolarController: PolarBleApiDeviceInfoObserver {
    nonisolated func batteryLevelReceived(_ identifier: String, batteryLevel: UInt) {
        let level = Int(batteryLevel)
        onMain(identifier) { $0.batteryChanged(level) }
    }

    nonisolated func batteryChargingStatusReceived(_ identifier: String, chargingStatus: BleBasClient.ChargeState) {
        let text = "\(chargingStatus)", charging = chargingStatus == .charging
        onMain(identifier) { $0.chargingChanged(text, charging: charging) }
    }

    nonisolated func disInformationReceived(_ identifier: String, uuid: CBUUID, value: String) {
        let key = uuid.uuidString.uppercased()
        // строки датчика бывают в стиле C, с нулевым байтом на конце («1A90B335\0») — служебные символы долой
        let text = value.components(separatedBy: .controlCharacters).joined()
            .trimmingCharacters(in: .whitespacesAndNewlines)
        onMain(identifier) { $0.disReceived(key, text) }
    }

    nonisolated func disInformationReceivedWithKeysAsStrings(_ identifier: String, key: String, value: String) {}
}

extension PolarController: PolarBleApiDeviceFeaturesObserver {
    nonisolated func bleSdkFeatureReady(_ identifier: String, feature: PolarBleSdkFeature) {
        onMain(identifier) { $0.featureReady(feature) }
    }
}

extension PolarController: PolarBleApiLogger {
    nonisolated func message(_ str: String) { SdkLog.shared.write(str) }
}

extension PolarController: PolarBleApiPowerStateObserver {
    nonisolated func blePowerOn() {
        DispatchQueue.main.async {
            MainActor.assumeIsolated {
                self.log("Bluetooth телефона включён")
                for link in self.links { link.connect() }
            }
        }
    }

    nonisolated func blePowerOff() {
        DispatchQueue.main.async {
            MainActor.assumeIsolated { self.log("Bluetooth телефона выключен") }
        }
    }
}
