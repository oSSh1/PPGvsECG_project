import Foundation

enum Paths {
    static var documents: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }
    static var recordings: URL { documents.appendingPathComponent("Recordings", isDirectory: true) }
    static var appLog: URL { documents.appendingPathComponent("app_log.txt") }
    static var sdkLog: URL { documents.appendingPathComponent("sdk_log.txt") }
    static var sdkLogPrev: URL { documents.appendingPathComponent("sdk_log_prev.txt") }

    /// Свободное место на iPhone, которое iOS готова отдать приложению под важные данные.
    static func freeBytes() -> Int64? {
        let v = try? documents.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return v?.volumeAvailableCapacityForImportantUsage
    }
}

/// Общий журнал приложения: Documents/app_log.txt. Пишется всегда, даже без записи.
/// Файл трогается только из своей последовательной очереди.
final class AppLog: @unchecked Sendable {
    static let shared = AppLog()
    private let queue = DispatchQueue(label: "app.log")
    private let fmt: ISO8601DateFormatter = {   // местное время с поясом: 2026-10-17T02:08:51.123+03:00
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        f.timeZone = .autoupdatingCurrent
        return f
    }()

    func write(_ line: String) {
        let data = Data("\(fmt.string(from: Date())) \(line)\n".utf8)
        queue.async {
            if let h = try? FileHandle(forWritingTo: Paths.appLog) {
                _ = try? h.seekToEnd()
                try? h.write(contentsOf: data)
                try? h.close()
            } else {
                try? data.write(to: Paths.appLog)
            }
        }
    }
}

/// Какой датчик: у каждого своя связь, свои потоки и своя папка записи.
enum DeviceRole: String, CaseIterable, Identifiable {
    case verity, h10
    var id: String { rawValue }
    var title: String { self == .verity ? "Verity Sense" : "H10" }
    var short: String { self == .verity ? "Verity" : "H10" }
    /// Байт 7 заголовка файла: 0 — Verity (так записаны и все файлы до 29.10.2026), 1 — H10.
    var fileCode: UInt8 { self == .verity ? 0 : 1 }
    /// Подпапка датчика в папке записи: Recordings/rec_20261030_230500/Verity и …/H10.
    var folderName: String { self == .verity ? "Verity" : "H10" }
    /// Имя в эфире: «Polar Sense 1A90B335», «Polar H10 0A1B2C3D».
    func matches(_ name: String) -> Bool {
        self == .verity ? name.contains("Sense") || name.contains("Verity") : name.contains("H10")
    }
}

/// Журнал самого Polar SDK: Documents/sdk_log.txt (до 10 МБ, потом переезжает в sdk_log_prev.txt).
/// Не пишутся дампы кадров данных (длинные строки HEX) и «Factor not stored to settings» — SDK повторяет
/// её на каждый кадр PPG и ACC (больше 80 % всех строк, ничего не значит).
final class SdkLog: @unchecked Sendable {
    static let shared = SdkLog()
    static let maxBytes: UInt64 = 10_000_000
    private let queue = DispatchQueue(label: "sdk.log")
    private let fmt: ISO8601DateFormatter = {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        f.timeZone = .autoupdatingCurrent
        return f
    }()

    func write(_ line: String) {
        if line.contains(" HEX "), line.count > 160 { return }
        if line.contains("Factor not stored to settings") { return }
        let data = Data("\(fmt.string(from: Date())) \(line)\n".utf8)
        queue.async {
            let fm = FileManager.default
            if let size = (try? fm.attributesOfItem(atPath: Paths.sdkLog.path))?[.size] as? UInt64, size > Self.maxBytes {
                try? fm.removeItem(at: Paths.sdkLogPrev)
                try? fm.moveItem(at: Paths.sdkLog, to: Paths.sdkLogPrev)
            }
            if let h = try? FileHandle(forWritingTo: Paths.sdkLog) {
                _ = try? h.seekToEnd()
                try? h.write(contentsOf: data)
                try? h.close()
            } else {
                try? data.write(to: Paths.sdkLog)
            }
        }
    }
}

enum StreamKind: UInt8, CaseIterable {
    case ppg = 1, acc = 2, gyro = 3, ecg = 4, hr = 5
    var prefix: String {
        switch self { case .ppg: "ppg"; case .acc: "acc"; case .gyro: "gyro"; case .ecg: "ecg"; case .hr: "hr" }
    }
    var label: String {
        switch self { case .ppg: "PPG"; case .acc: "ACC"; case .gyro: "GYRO"; case .ecg: "ECG"; case .hr: "HR" }
    }
    /// Каналов в отсчёте: PPG — 3 оптических + ambient; ACC и GYRO — x, y, z; ECG — один отвод;
    /// HR — пульс, RR, контакт.
    var channels: Int {
        switch self { case .ppg: 4; case .acc, .gyro, .hr: 3; case .ecg: 1 }
    }
}

extension Data {
    mutating func appendLE<T: FixedWidthInteger>(_ value: T) {
        var v = value.littleEndian
        Swift.withUnsafeBytes(of: &v) { append(contentsOf: $0) }
    }
}

/// Запись потоков в двоичные файлы, по файлу на каждый час местного времени и на каждый поток:
/// ppg_20261017_02.bin — PPG с 02:00 до 02:59 по часам телефона. Если часы перевели назад (смена пояса)
/// и файл этого часа уже есть давно, заводится ppg_20261017_02_2.bin — каждый файл остаётся непрерывным.
/// Одна запись — одна папка Recordings/rec_<время начала>/, в ней по подпапке на датчик (Verity, H10)
/// и у каждого датчика свой RecordingWriter. (До 30.10.2026: rec_… — Verity, h10_… — H10, рядом.)
///
/// Формат файла (всё little-endian), читается tools/vlog_read.py:
///   заголовок, 20 байт: "VLOG" | версия u8 = 1 | вид u8 (1 PPG, 2 ACC, 3 GYRO, 4 ECG, 5 HR) | каналов u8 |
///                      датчик u8 (0 Verity, 1 H10) | номинальная частота u16 | пояс i16 (минуты от UTC,
///                      в которых назван файл; 0 — файлы до 18.10.2026, названные по UTC) |
///                      время создания файла i64 (нс Unix)
///   далее пачки: магия u16 = 0xB47C | отсчётов u16 | каналов u8 | флаги u8 |
///                время телефона при приёме пачки i64 (нс Unix) |
///                отсчёты: время датчика u64 (нс, отсчёт Polar) + каналы i32 × каналов
///   флаги: бит 0 — первая пачка после запуска потока (перед ней в данных разрыв).
///   Число каналов записано в каждой пачке: у PPG могут встречаться кадры другого типа.
///   Единицы: PPG — сырые отсчёты АЦП, ACC — мили-g, GYRO — милли-градусы/с, ECG — микровольты.
///   HR (H10, стандартный сервис пульса): одна пачка — одно уведомление, отсчёт — один RR-интервал
///   (или один отсчёт с RR = 0, если в уведомлении RR нет); каналы — пульс уд/мин | RR мс | контакт
///   (1 есть, 0 нет, −1 датчик не сообщает). Своего времени у этих уведомлений нет, поэтому в поле
///   «время датчика» записано время телефона при приёме, как и в заголовке пачки.
actor RecordingWriter {
    static let fileMagic = Data("VLOG".utf8)
    static let batchMagic: UInt16 = 0xB47C
    static let flagStreamStart: UInt8 = 1

    let dir: URL
    let device: DeviceRole
    private(set) var bytesWritten: Int64 = 0
    private(set) var lostBytes: Int64 = 0
    private var files: [StreamKind: (hour: String, handle: FileHandle)] = [:]
    private var buffers: [StreamKind: Data] = [:]
    private var lastFlush = Date()
    private var failing = false
    private let hourFmt: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = .autoupdatingCurrent
        f.dateFormat = "yyyyMMdd_HH"
        return f
    }()
    private let isoFmt: ISO8601DateFormatter = {   // местное время с поясом: 2026-10-17T02:08:51+03:00
        let f = ISO8601DateFormatter()
        f.timeZone = .autoupdatingCurrent
        return f
    }()

    init(dir: URL, device: DeviceRole) throws {
        self.dir = dir
        self.device = device
        let fm = FileManager.default
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        // сессия может продолжаться после перезапуска приложения — учесть уже записанное
        let urls = (try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.fileSizeKey])) ?? []
        bytesWritten = urls.reduce(0) { $0 + Int64((try? $1.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) }
    }

    static func nowNs() -> Int64 { Int64(Date().timeIntervalSince1970 * 1_000_000_000) }

    /// Возвращает текст ошибки, когда запись на диск перестаёт получаться
    /// (один раз; следующий — только после хотя бы одной удачной записи).
    @discardableResult
    func append(_ kind: StreamKind, nominalRate: Int, samples: [(UInt64, [Int32])],
                phoneNs: Int64, flags: UInt8 = 0) -> String? {
        guard let first = samples.first else { return nil }
        let channels = first.1.count
        let n = min(samples.count, Int(UInt16.max))
        var error: String?
        let hour = hourFmt.string(from: Date())
        if files[kind]?.hour != hour {
            error = rotate(kind, hour: hour, nominalRate: nominalRate, channels: channels)
        }
        var d = buffers[kind] ?? Data()
        d.appendLE(Self.batchMagic)
        d.appendLE(UInt16(n))
        d.append(UInt8(clamping: channels))
        d.append(flags)
        d.appendLE(phoneNs)
        for (ts, ch) in samples.prefix(n) {
            d.appendLE(ts)
            for i in 0..<channels { d.appendLE(i < ch.count ? ch[i] : Int32.min) }
        }
        buffers[kind] = d
        if d.count > 64 * 1024 || Date().timeIntervalSince(lastFlush) > 5 {
            error = flush() ?? error
        }
        return error
    }

    private func rotate(_ kind: StreamKind, hour: String, nominalRate: Int, channels: Int) -> String? {
        let error = flush(kind)
        if let old = files[kind] { try? old.handle.close() }
        files[kind] = nil
        let url = fileURL(kind, hour: hour)
        let fm = FileManager.default
        if !fm.fileExists(atPath: url.path) {
            var h = Data()
            h.append(Self.fileMagic)
            h.append(UInt8(1)); h.append(kind.rawValue); h.append(UInt8(clamping: channels)); h.append(device.fileCode)
            h.appendLE(UInt16(clamping: nominalRate))
            h.appendLE(Int16(clamping: TimeZone.autoupdatingCurrent.secondsFromGMT() / 60))
            h.appendLE(Self.nowNs())
            guard fm.createFile(atPath: url.path, contents: h) else {
                return fail("не создаётся файл \(url.lastPathComponent)")
            }
            bytesWritten += Int64(h.count)
        }
        do {
            let handle = try FileHandle(forWritingTo: url)
            try handle.seekToEnd()
            files[kind] = (hour, handle)
        } catch {
            return fail("не открывается \(url.lastPathComponent): \(error.localizedDescription)")
        }
        return error
    }

    /// Файл этого часа. Уже существующий дописывается (приложение перезапускалось в тот же час;
    /// при переводе часов на зиму час повторяется — тоже сюда, порядок записи сохраняется).
    /// Но если он создан больше двух часов назад, часы телефона перевели назад — нужен новый файл.
    private func fileURL(_ kind: StreamKind, hour: String) -> URL {
        var url = dir.appendingPathComponent("\(kind.prefix)_\(hour).bin")
        var n = 1
        while let created = Self.createdNs(of: url), Self.nowNs() - created > 2 * 3_600_000_000_000 {
            n += 1
            url = dir.appendingPathComponent("\(kind.prefix)_\(hour)_\(n).bin")
        }
        return url
    }

    /// Время создания из заголовка файла; nil — файла нет или заголовок не читается.
    private static func createdNs(of url: URL) -> Int64? {
        guard let h = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? h.close() }
        guard let d = try? h.read(upToCount: 20), d.count == 20, d.prefix(4) == fileMagic else { return nil }
        return Int64(littleEndian: d.subdata(in: 12..<20).withUnsafeBytes { $0.loadUnaligned(as: Int64.self) })
    }

    private func flush(_ kind: StreamKind) -> String? {
        guard let d = buffers[kind], !d.isEmpty else { return nil }
        buffers[kind] = Data()
        guard let f = files[kind] else {
            lostBytes += Int64(d.count)
            return fail("\(kind.prefix): файл не открыт, данные пачки потеряны")
        }
        do {
            try f.handle.write(contentsOf: d)
            bytesWritten += Int64(d.count)
            failing = false
            return nil
        } catch {
            lostBytes += Int64(d.count)
            return fail("\(kind.prefix): запись на диск не удалась — \(error.localizedDescription)")
        }
    }

    private func fail(_ message: String) -> String? {
        defer { failing = true }
        return failing ? nil : message
    }

    @discardableResult
    func flush() -> String? {
        let errors = StreamKind.allCases.compactMap { flush($0) }
        lastFlush = Date()
        return errors.first
    }

    func close() {
        flush()
        for (_, f) in files { try? f.handle.synchronize(); try? f.handle.close() }
        files = [:]
    }

    /// Отметка в events.csv: время телефона, ISO-время, метка, подробности.
    func event(_ label: String, details: String = "") {
        let url = dir.appendingPathComponent("events.csv")
        let safe = details.components(separatedBy: .controlCharacters).joined(separator: " ")
            .replacingOccurrences(of: "\"", with: "'")
        let line = "\(Self.nowNs()),\(isoFmt.string(from: Date())),\(label),\"\(safe)\"\n"
        if let h = try? FileHandle(forWritingTo: url) {
            _ = try? h.seekToEnd(); try? h.write(contentsOf: Data(line.utf8)); try? h.close()
        } else {
            try? Data(("phone_unix_ns,iso_time,label,details\n" + line).utf8).write(to: url)
        }
    }
}
