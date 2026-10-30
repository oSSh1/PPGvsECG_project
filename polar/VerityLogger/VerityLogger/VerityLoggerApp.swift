import SwiftUI
import UIKit

/// Контроллер создаётся при запуске процесса — и когда iOS сама поднимает приложение в фоне
/// по событию Bluetooth (окна тогда нет, и @StateObject мог бы не создаться вовсе).
/// Apple требует пересоздать CBCentralManager с тем же restoreIdentifier до конца didFinishLaunching.
@MainActor
final class AppDelegate: NSObject, UIApplicationDelegate {
    let controller = PolarController()

    func application(_ application: UIApplication,
                     didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil) -> Bool {
        if launchOptions?[.bluetoothCentrals] != nil {
            controller.log("iOS подняла приложение в фоне по событию Bluetooth")
        }
        return true
    }
}

@main
struct VerityLoggerApp: App {
    @UIApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(appDelegate.controller)
        }
        .onChange(of: scenePhase) { _, phase in
            appDelegate.controller.scenePhaseChanged(phase)
        }
    }
}
