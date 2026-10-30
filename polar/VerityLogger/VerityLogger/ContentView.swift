import SwiftUI
import Combine

struct ContentView: View {
    @EnvironmentObject var pc: PolarController
    /// Открывается последняя вкладка: verity, h10 или marks.
    @AppStorage("selectedTab") private var tab = "verity"

    var body: some View {
        TabView(selection: $tab) {
            DeviceScreen(link: pc.verity).tag("verity")
            DeviceScreen(link: pc.h10).tag("h10")
            MarksScreen().tag("marks")
        }
    }
}

// MARK: - экран одного датчика

struct DeviceScreen: View {
    @EnvironmentObject var pc: PolarController
    @ObservedObject var link: DeviceLink
    @State private var showScan = false
    @State private var confirmStop = false
    @State private var now = Date()
    private let clock = Timer.publish(every: 1, on: .main, in: .common).autoconnect()

    private var verity: Bool { link.role == .verity }

    var body: some View {
        NavigationStack {
            Form {
                deviceSection
                if link.isRecording {
                    // во время записи главное — график и потоки; настройки всё равно заблокированы
                    recordingSection
                    deviceMarksSection
                    settingsSection
                } else {
                    settingsSection
                    recordingSection
                }
            }
            .navigationTitle(link.role.title)
            .sheet(isPresented: $showScan) { ScanView(link: link).environmentObject(pc) }
            .onReceive(clock) { now = $0 }
        }
        .tabItem { Label(link.role.short, systemImage: verity ? "waveform.path" : "heart.text.square") }
        .badge(link.isRecording ? Text("●") : nil)
    }

    // MARK: датчик

    private var deviceSection: some View {
        Section("Датчик") {
            if let name = link.deviceName {
                LabeledContent("Устройство", value: name)
                LabeledContent("Связь") {
                    Text(link.conn.rawValue + (link.conn == .connected ? "" : " · \(duration(now.timeIntervalSince(link.connSince)))"))
                        .foregroundStyle(connColor)
                }
                LabeledContent(verity ? "Батарея" : "Батарейка", value: link.battery.map { "\($0) %" } ?? "—")
                LabeledContent("Прошивка", value: link.firmware ?? "—")
                if verity {
                    LabeledContent("Режим SDK", value: link.sdkModeOn.map { $0 ? "включён" : "выключен" } ?? "—")
                }
                if let problem = link.problem {
                    Text(problem).font(.caption).foregroundStyle(.red)
                }
                if let fw = link.firmwareStatus {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Обновление прошивки").bold()
                        Text(fw).font(.caption).foregroundStyle(.orange)
                        Text("Не закрывай приложение и не снимай датчик, пока обновление не закончится.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
            } else {
                Text(verity ? "Датчик не выбран" : "H10 не выбран — надень пояс (смочи электроды), H10 проснётся и будет виден в поиске")
                    .foregroundStyle(.secondary)
            }
            HStack {
                Button("Найти датчик") { showScan = true; pc.scan() }
                    .disabled(link.isRecording)
                Spacer()
                if link.deviceId != nil && link.conn == .disconnected {
                    Button("Подключить") { link.connect() }
                }
            }
        }
    }

    private var connColor: Color {
        switch link.conn {
        case .connected: return .green
        case .connecting: return .orange
        case .disconnected: return .red
        }
    }

    // MARK: настройки

    @ViewBuilder
    private var settingsSection: some View {
        if verity {
            Section {
                Toggle("Режим SDK (высокие частоты)", isOn: $link.useSdkMode)
                Picker("PPG, Гц", selection: $link.ppgRate) {
                    ForEach(link.useSdkMode ? DeviceLink.ppgRatesSDK : [55], id: \.self) { Text("\($0)").tag($0) }
                }
                Picker("Акселерометр, Гц", selection: $link.accRate) {
                    ForEach(link.useSdkMode ? DeviceLink.accRatesSDK : [52], id: \.self) { Text("\($0)").tag($0) }
                }
                Picker("Диапазон ACC, ±g", selection: $link.accRange) {
                    ForEach(link.useSdkMode ? DeviceLink.accRanges : [8], id: \.self) { Text("\($0)").tag($0) }
                }
                Toggle("Гироскоп", isOn: $link.useGyro)
                if link.useGyro {
                    Picker("Гироскоп, Гц", selection: $link.gyroRate) {
                        ForEach(link.useSdkMode ? DeviceLink.gyroRatesSDK : [52], id: \.self) { Text("\($0)").tag($0) }
                    }
                    Picker("Диапазон гироскопа, ±°/с", selection: $link.gyroRange) {
                        ForEach(link.useSdkMode ? DeviceLink.gyroRanges : [2000], id: \.self) { Text("\($0)").tag($0) }
                    }
                }
                LabeledContent("Объём в сутки", value: bytes(Int64(link.bytesPerDay)))
            } header: {
                Text("Настройки")
            } footer: {
                Text(link.useSdkMode
                     ? "В режиме SDK встроенные пульс и PP-интервалы датчика выключены. После каждой зарядки режим включается заново автоматически."
                     : "Обычный режим: PPG 55 Гц, ACC и гироскоп 52 Гц.")
            }
            .disabled(link.isRecording)
        } else {
            Section {
                LabeledContent("ЭКГ, Гц", value: "\(DeviceLink.h10EcgRate)")
                Picker("Акселерометр, Гц", selection: $link.accRate) {
                    ForEach(DeviceLink.h10AccRates, id: \.self) { Text("\($0)").tag($0) }
                }
                Picker("Диапазон ACC, ±g", selection: $link.accRange) {
                    ForEach(DeviceLink.h10AccRanges, id: \.self) { Text("\($0)").tag($0) }
                }
                Toggle("Пульс и RR-интервалы H10", isOn: $link.useHr)
                LabeledContent("Объём в сутки", value: bytes(Int64(link.bytesPerDay)))
            } header: {
                Text("Настройки")
            } footer: {
                Text("ЭКГ — один отвод, 130 Гц, в микровольтах. RR-интервалы H10 считает сам по своей внутренней ЭКГ — запасной эталон ударов (приходят с опозданием на 2–3 с). Настоящая частота акселерометра выше номинала: «50 Гц» ≈ 53.8 Гц — в анализе время брать из меток.")
            }
            .disabled(link.isRecording)
        }
    }

    // MARK: запись

    private var recordingSection: some View {
        Section("Запись") {
            if link.isRecording {
                LabeledContent("Сессия", value: link.sessionName ?? "—")
                if let start = link.sessionStart {
                    LabeledContent("Идёт", value: duration(now.timeIntervalSince(start)))
                }
                if verity {
                    streamRow(.ppg, note: link.ppgLayout.map { "каналы: \($0)" })
                    WavePanel(buffer: link.preview, style: .ppg,
                              caption: "PPG, канал 0. Ровные повторяющиеся волны — датчик сидит хорошо.",
                              storageKey: "wave.verity.window", defaultWindow: .s10)
                    streamRow(.acc, note: nil)
                    if link.useGyro { streamRow(.gyro, note: nil) }
                } else {
                    streamRow(.ecg, note: nil)
                    WavePanel(buffer: link.preview, style: .ecg,
                              caption: "ЭКГ, последние минуты. Чёткие узкие зубцы R — пояс сидит хорошо. Проведи пальцем, чтобы посмотреть назад.",
                              storageKey: "wave.h10.window", defaultWindow: .m3)
                    streamRow(.acc, note: nil)
                    if link.useHr { hrRow }
                }
                LabeledContent("Записано", value: bytes(link.sessionBytes))
                if let error = link.writeError {
                    Text("Ошибка записи — \(error)").font(.caption).foregroundStyle(.red)
                }
                LabeledContent("Обрывов связи", value: "\(link.disconnects)")
                if let since = link.pausedSince {
                    Text((verity ? "Датчик на зарядке " : "Пояс снят ") + duration(now.timeIntervalSince(since))
                         + ". Тревога «нет данных» отложена; когда данные пойдут, запись продолжится сама.")
                        .font(.caption).foregroundStyle(.orange)
                }
                if pc.notificationsAllowed == false {
                    Text("Уведомления выключены — о потере данных приложение сообщить не сможет. Настройки → Verity Logger → Уведомления.")
                        .font(.caption).foregroundStyle(.orange)
                }
                Button("Остановить запись \(link.role.short)", role: .destructive) { confirmStop = true }
                    .confirmationDialog("Остановить запись \(link.role.title)?", isPresented: $confirmStop, titleVisibility: .visible) {
                        Button("Остановить", role: .destructive) { link.stopRecording() }
                    } message: {
                        Text("Продолжить эту же сессию потом будет нельзя — начнётся новая папка. Запись другого датчика не остановится.")
                    }
            } else {
                if pc.canStartAll {
                    Button { pc.startAll() } label: {
                        Label("Начать запись обоих датчиков", systemImage: "record.circle")
                    }
                }
                Button("Начать запись только \(link.role.short)") { link.startRecording() }
                    .disabled(link.deviceId == nil)
                Text("Файлы: «Файлы» → На iPhone → Verity Logger → Recordings → rec_<время начала> → \(link.role.folderName). "
                     + "Если другой датчик уже пишет — запись попадёт в его папку.")
                    .font(.footnote).foregroundStyle(.secondary)
            }
            if let free = pc.freeBytes {
                let perDay = pc.bytesPerDay
                let days = perDay > 0 ? Double(free) / perDay : 0
                LabeledContent("Свободно на iPhone", value: "\(bytes(free)) ≈ \(Int(days)) сут")
                    .foregroundStyle(days < 2 ? .red : .primary)
            }
        }
    }

    private func streamRow(_ kind: StreamKind, note: String?) -> some View {
        let st = link.stats[kind] ?? StreamStats()
        let age = st.last.map { now.timeIntervalSince($0) }
        let stale = (age ?? .infinity) > 5
        return VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(kind.label).bold()
                Spacer()
                Text(String(format: "%.0f Гц", st.hz) + (st.fs.map { " из \($0)" } ?? ""))
                    .foregroundStyle(stale ? .red : .primary)
            }
            Text("отсчётов \(st.count)" + (age.map { ", последний \(duration($0)) назад" } ?? ", данных ещё нет"))
                .font(.caption).foregroundStyle(.secondary)
            if let note {
                Text(note).font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private var hrRow: some View {
        let st = link.stats[.hr] ?? StreamStats()
        let age = link.hr.map { now.timeIntervalSince($0.at) }
        return VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text("Пульс H10").bold()
                Spacer()
                if let h = link.hr {
                    Text("\(h.bpm) уд/мин" + (h.rrMs.map { " · RR \($0) мс" } ?? ""))
                        .foregroundStyle((age ?? .infinity) > 5 ? .red : .primary)
                } else {
                    Text("—")
                }
            }
            HStack(spacing: 4) {
                switch link.hr?.contact {
                case .some(true): Text("контакт с кожей есть").foregroundStyle(.green)
                case .some(false): Text("нет контакта — смочи электроды, подтяни пояс").foregroundStyle(.red)
                case .none: Text("контакт: —").foregroundStyle(.secondary)
                }
                Text("· RR записано \(st.count)").foregroundStyle(.secondary)
            }
            .font(.caption)
        }
    }

    // MARK: отметки этого датчика

    private var deviceMarksSection: some View {
        Section {
            LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())]) {
                ForEach(link.deviceMarks, id: \.self) { l in
                    Button(l) { link.mark(l) }.buttonStyle(.bordered)
                }
            }
            if let m = link.lastMark {
                Text("Последняя: \(m)").font(.caption).foregroundStyle(.secondary)
            }
        } header: {
            Text("Отметки \(link.role.short)")
        } footer: {
            Text(verity
                 ? "«Зарядка — начало»: сними датчик на зарядку — тревога «нет данных» отложится на 3 часа. Общие отметки (сон, синхро-стук) — на вкладке «Отметки»."
                 : "«Пояс снят»: тревога «нет данных» отложится на 3 часа; когда наденешь пояс, запись продолжится сама. Общие отметки — на вкладке «Отметки».")
        }
    }
}

// MARK: - общие отметки и журнал

struct MarksScreen: View {
    @EnvironmentObject var pc: PolarController
    @State private var customMark = ""

    var body: some View {
        NavigationStack {
            Form {
                Section("Запись") {
                    if let folder = pc.currentFolder {
                        LabeledContent("Папка", value: folder)
                    }
                    LinkStatusRow(link: pc.verity)
                    LinkStatusRow(link: pc.h10)
                    if pc.canStartAll {
                        Button { pc.startAll() } label: {
                            Label("Начать запись обоих датчиков", systemImage: "record.circle")
                        }
                    }
                }
                Section {
                    LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())]) {
                        ForEach(PolarController.marks, id: \.self) { l in
                            Button(l) { pc.markAll(l) }.buttonStyle(.bordered)
                        }
                    }
                    HStack {
                        TextField("Своя отметка", text: $customMark)
                        Button("Записать") { pc.markAll(customMark); customMark = "" }
                            .disabled(customMark.trimmingCharacters(in: .whitespaces).isEmpty)
                    }
                    if let m = pc.lastMark {
                        Text("Последняя: \(m)").font(.caption).foregroundStyle(.secondary)
                    }
                } header: {
                    Text("Отметки во все идущие записи")
                } footer: {
                    Text(pc.anyRecording
                         ? "«Синхро-стук»: нажми и сразу постучи по датчикам 3 раза — по всплеску акселерометров записи потом точно сводятся между собой и с другими приборами."
                         : "Запись не идёт — отметки появятся, когда начнётся запись хотя бы одного датчика.")
                }
                .disabled(!pc.anyRecording)
                Section("Журнал") {
                    ForEach(Array(pc.logLines.prefix(40).enumerated()), id: \.offset) { _, line in
                        Text(line).font(.caption.monospaced())
                    }
                }
            }
            .navigationTitle("Отметки")
        }
        .tabItem { Label("Отметки", systemImage: "flag") }
    }
}

/// Строка состояния датчика на вкладке «Отметки»: пишет ли и сколько.
struct LinkStatusRow: View {
    @ObservedObject var link: DeviceLink

    var body: some View {
        LabeledContent(link.role.title) {
            if link.deviceId == nil {
                Text("не выбран").foregroundStyle(.secondary)
            } else if link.isRecording, let start = link.sessionStart {
                Text("пишет с \(start.formatted(date: .omitted, time: .shortened))").foregroundStyle(.green)
            } else {
                Text(link.conn == .connected ? "подключён, не пишет" : link.conn.rawValue).foregroundStyle(.secondary)
            }
        }
    }
}

// MARK: - поиск

struct ScanView: View {
    @EnvironmentObject var pc: PolarController
    @ObservedObject var link: DeviceLink
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                if pc.found.isEmpty {
                    Text(pc.scanning
                         ? (link.role == .verity ? "Ищу… Включи датчик и отключи его от Polar Flow."
                                                 : "Ищу… Надень пояс с H10 и смочи электроды — без контакта с кожей H10 спит.")
                         : "Ничего не найдено")
                        .foregroundStyle(.secondary)
                }
                // подходящие этой роли — сверху
                ForEach(pc.found.sorted { link.role.matches($0.name) && !link.role.matches($1.name) }) { d in
                    let other = pc.owner(of: d.id).flatMap { $0 === link ? nil : $0 }
                    Button {
                        pc.select(d, for: link)
                        dismiss()
                    } label: {
                        HStack {
                            VStack(alignment: .leading) {
                                Text(d.name)
                                Text(other.map { "\(d.id) · уже выбран как \($0.role.title)" } ?? d.id)
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                            Spacer()
                            Text("\(d.rssi) дБм").font(.caption)
                        }
                    }
                    .disabled(other != nil)
                }
            }
            .navigationTitle(link.role == .verity ? "Поиск Verity" : "Поиск H10")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Закрыть") { pc.stopScan(); dismiss() }
                }
                ToolbarItem(placement: .primaryAction) {
                    if pc.scanning { ProgressView() } else { Button("Ещё раз") { pc.scan() } }
                }
            }
        }
    }
}

// MARK: - форматирование

private func bytes(_ n: Int64) -> String {
    ByteCountFormatter.string(fromByteCount: n, countStyle: .file)
}

private func duration(_ seconds: TimeInterval) -> String {
    let s = Int(max(0, seconds))
    let d = s / 86400, h = s % 86400 / 3600, m = s % 3600 / 60
    if d > 0 { return "\(d) д \(h) ч" }
    if h > 0 { return "\(h) ч \(m) мин" }
    if m > 0 { return "\(m) мин" }
    return "\(s) с"
}
