import Foundation
import CoreBluetooth

/// Диагностика без Polar SDK: свой CBCentralManager (без восстановления состояния) смотрит,
/// что датчик рассылает в эфир и какие сервисы отдаёт при подключении. Пишет всё в журнал.
/// Запускается с Mac: -vlTest "diag:H10" (подстрока имени датчика).
@MainActor
final class BleProbe: NSObject {
    private var central: CBCentralManager!
    private let nameFilter: String
    private let log: (String) -> Void
    private var target: CBPeripheral?
    private var adCount: [UUID: Int] = [:]
    private var pending = 0
    private var finished = false

    init(nameFilter: String, log: @escaping (String) -> Void) {
        self.nameFilter = nameFilter
        self.log = log
        super.init()
        central = CBCentralManager(delegate: self, queue: .main, options: [CBCentralManagerOptionShowPowerAlertKey: false])
        Task { @MainActor [weak self] in
            try? await Task.sleep(for: .seconds(40))
            self?.finish("время вышло")
        }
    }

    private func finish(_ why: String) {
        guard !finished else { return }
        finished = true
        central.stopScan()
        if let t = target { central.cancelPeripheralConnection(t) }
        log("Диагностика: конец (\(why))")
    }

    fileprivate func poweredOn() {
        let known = central.retrieveConnectedPeripherals(withServices: [CBUUID(string: "180A"), CBUUID(string: "FEEE"),
                                                                         CBUUID(string: "180D")])
        log("Диагностика: уже подключены к iPhone: " + known.map { "\($0.name ?? "?") \($0.identifier)" }.joined(separator: "; "))
        central.scanForPeripherals(withServices: nil, options: [CBCentralManagerScanOptionAllowDuplicatesKey: true])
        log("Диагностика: слушаю эфир 8 с")
        Task { @MainActor [weak self] in
            try? await Task.sleep(for: .seconds(8))
            guard let self, !self.finished else { return }
            self.central.stopScan()
            let p = self.target ?? known.first { ($0.name ?? "").contains(self.nameFilter) }
            guard let p else { self.finish("датчик в эфире не найден"); return }
            self.target = p
            p.delegate = self
            self.log("Диагностика: до обнаружения у объекта сервисов: \(p.services?.count ?? 0); подключаюсь своим менеджером")
            self.central.connect(p, options: nil)
        }
    }

    fileprivate func advertised(_ p: CBPeripheral, _ ad: [String: Any], rssi: NSNumber) {
        let name = (ad[CBAdvertisementDataLocalNameKey] as? String) ?? p.name ?? ""
        guard name.contains(nameFilter) else { return }
        let n = adCount[p.identifier, default: 0]
        adCount[p.identifier] = n + 1
        if target == nil { target = p }
        guard n < 4 else { return }    // первые пакеты — достаточно
        var parts = ["\(name) rssi=\(rssi)"]
        for (k, v) in ad.sorted(by: { $0.key < $1.key }) where k != CBAdvertisementDataLocalNameKey {
            if let d = v as? Data {
                parts.append("\(k)=\(d.map { String(format: "%02X", $0) }.joined(separator: " "))")
            } else {
                parts.append("\(k)=\(v)")
            }
        }
        log("Диагностика: эфир — " + parts.joined(separator: " | "))
    }

    fileprivate func connected(_ p: CBPeripheral) {
        log("Диагностика: подключён своим менеджером, сервисов у объекта до запроса: \(p.services?.count ?? 0); обнаруживаю")
        p.discoverServices(nil)
    }

    fileprivate func services(_ p: CBPeripheral, _ error: Error?) {
        let list = p.services ?? []
        log("Диагностика: сервисов \(list.count): " + list.map { $0.uuid.uuidString }.joined(separator: ", ")
            + (error.map { " (ошибка \($0))" } ?? ""))
        pending = list.count
        if list.isEmpty { finish("сервисов нет") }
        for s in list { p.discoverCharacteristics(nil, for: s) }
    }

    fileprivate func characteristics(_ s: CBService, _ error: Error?) {
        let chars = (s.characteristics ?? []).map { "\($0.uuid.uuidString)/0x\(String($0.properties.rawValue, radix: 16))" }
        log("Диагностика:   \(s.uuid.uuidString): " + chars.joined(separator: ", ") + (error.map { " (ошибка \($0))" } ?? ""))
        pending -= 1
        if pending <= 0 { finish("все сервисы перечислены") }
    }
}

extension BleProbe: CBCentralManagerDelegate, CBPeripheralDelegate {
    nonisolated func centralManagerDidUpdateState(_ c: CBCentralManager) {
        let state = c.state
        MainActor.assumeIsolated {
            log("Диагностика: Bluetooth state=\(state.rawValue)")
            if state == .poweredOn { poweredOn() }
        }
    }

    nonisolated func centralManager(_ c: CBCentralManager, didDiscover p: CBPeripheral,
                                    advertisementData ad: [String: Any], rssi: NSNumber) {
        nonisolated(unsafe) let ad = ad
        MainActor.assumeIsolated { advertised(p, ad, rssi: rssi) }
    }

    nonisolated func centralManager(_ c: CBCentralManager, didConnect p: CBPeripheral) {
        MainActor.assumeIsolated { connected(p) }
    }

    nonisolated func centralManager(_ c: CBCentralManager, didFailToConnect p: CBPeripheral, error: Error?) {
        let text = "\(String(describing: error))"
        MainActor.assumeIsolated { log("Диагностика: не подключился — \(text)"); finish("нет подключения") }
    }

    nonisolated func peripheral(_ p: CBPeripheral, didDiscoverServices error: Error?) {
        MainActor.assumeIsolated { services(p, error) }
    }

    nonisolated func peripheral(_ p: CBPeripheral, didDiscoverCharacteristicsFor s: CBService, error: Error?) {
        MainActor.assumeIsolated { characteristics(s, error) }
    }
}
