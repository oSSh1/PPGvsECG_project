import SwiftUI

/// Последние минуты сигнала для графика на экране. Время берётся из меток датчика: дыра в данных
/// (обрыв, перезапуск потока) заполняется пустыми точками, поэтому куски не склеиваются
/// и шкала времени на графике честная.
struct WaveBuffer {
    static let seconds = 300.0

    private(set) var values: [Float] = []
    /// Сколько точек выброшено из начала: у values[i] сквозной номер dropped + i.
    private(set) var dropped = 0
    /// Точек в секунду после прореживания.
    private(set) var rate = 0.0
    private var factor = 1
    private var stepNs = 0.0
    private var lastTs: UInt64 = 0
    private var sum = 0.0
    private var count = 0

    /// Сквозной номер точки, которая придёт следующей.
    var total: Int { dropped + values.count }
    var isEmpty: Bool { values.isEmpty }

    /// fs — частота потока; target — до какой частоты прореживать (среднее по группе отсчётов).
    mutating func add(_ samples: [(UInt64, [Int32])], fs: Int, target: Int, channel: Int = 0) {
        guard fs > 0, !samples.isEmpty else { return }
        let f = max(1, fs / max(target, 1))
        if f != factor || rate == 0 {
            clear()
            factor = f
            rate = Double(fs) / Double(f)
            stepNs = 1e9 / rate
        }
        for (ts, ch) in samples {
            guard channel < ch.count, ch[channel] != Int32.min else { continue }
            sum += Double(ch[channel])
            count += 1
            if count >= factor {
                append(Float(sum / Double(count)), ts: ts)
                sum = 0
                count = 0
            }
        }
        let cap = Int(Self.seconds * rate)
        if values.count > cap + cap / 10 {   // выбрасывать порциями, а не по точке
            let extra = values.count - cap
            values.removeFirst(extra)
            dropped += extra
        }
    }

    private mutating func append(_ v: Float, ts: UInt64) {
        if lastTs != 0 {
            if ts <= lastTs || Double(ts - lastTs) > Self.seconds * 1e9 {
                clear()                      // часы датчика пошли назад или дыра длиннее всего графика
            } else {
                let missing = Int((Double(ts - lastTs) / stepNs).rounded()) - 1
                if missing >= 2 {
                    values.append(contentsOf: repeatElement(Float.nan, count: min(missing, Int(Self.seconds * rate))))
                }
            }
        }
        values.append(v)
        lastTs = ts
    }

    /// Новый поток или новая частота: старые точки убираются, сквозная нумерация продолжается.
    mutating func clear() {
        dropped += values.count
        values.removeAll(keepingCapacity: true)
        lastTs = 0
        sum = 0
        count = 0
    }
}

/// Длина окна на экране.
enum WaveWindow: Double, CaseIterable, Identifiable {
    case s10 = 10, s30 = 30, m1 = 60, m3 = 180, m5 = 300
    var id: Double { rawValue }
    var label: String {
        switch self { case .s10: "10 с"; case .s30: "30 с"; case .m1: "1 мин"; case .m3: "3 мин"; case .m5: "5 мин" }
    }
}

/// График с выбором окна и прокруткой назад в пределах буфера (5 минут).
struct WavePanel: View {
    let buffer: WaveBuffer
    let style: WaveformView.Style
    let caption: String
    @AppStorage private var window: Double
    @State private var anchor: Int?

    init(buffer: WaveBuffer, style: WaveformView.Style, caption: String, storageKey: String, defaultWindow: WaveWindow) {
        self.buffer = buffer
        self.style = style
        self.caption = caption
        _window = AppStorage(wrappedValue: defaultWindow.rawValue, storageKey)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Picker("Окно", selection: $window) {
                ForEach(WaveWindow.allCases) { Text($0.label).tag($0.rawValue) }
            }
            .pickerStyle(.segmented)
            ZStack(alignment: .topTrailing) {
                WaveformView(buffer: buffer, window: window, style: style, anchor: $anchor)
                    .frame(height: style == .ecg ? 190 : 120)
                if anchor != nil {
                    Button("Сейчас") { anchor = nil }
                        .font(.caption.bold())
                        .buttonStyle(.borderedProminent)
                        .controlSize(.mini)
                        .padding(4)
                }
            }
            Text(caption + (anchor == nil ? "" : " Листаешь назад — «Сейчас» вернёт к живому сигналу."))
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}

/// Сам график. Если точек больше, чем столбцов экрана, рисуется огибающая min/max по столбцу —
/// пики R не теряются и на пятиминутном окне.
struct WaveformView: View {
    enum Style { case ecg, ppg }

    let buffer: WaveBuffer
    let window: Double
    let style: Style
    @Binding var anchor: Int?
    @State private var dragStartRight: Int?

    private static let labelHeight: CGFloat = 14

    var body: some View {
        GeometryReader { geo in
            Canvas { ctx, size in draw(&ctx, size) }
                .contentShape(Rectangle())
                // одновременно со скроллом страницы: вертикальное движение пальца прокручивает экран,
                // горизонтальное — листает график
                .simultaneousGesture(
                    DragGesture(minimumDistance: 10)
                        .onChanged { g in
                            guard buffer.rate > 0, geo.size.width > 0 else { return }
                            if dragStartRight == nil, abs(g.translation.height) > abs(g.translation.width) { return }
                            let start = dragStartRight ?? right
                            if dragStartRight == nil { dragStartRight = start }
                            let shift = Int((Double(g.translation.width) / Double(geo.size.width) * window * buffer.rate).rounded())
                            setRight(start - shift)
                        }
                        .onEnded { _ in dragStartRight = nil }
                )
                .onTapGesture(count: 2) { anchor = nil }
        }
    }

    /// Сквозной номер точки у правого края: «сейчас» или место, куда пролистали.
    private var right: Int {
        guard let a = anchor else { return buffer.total }
        return min(max(a, buffer.dropped + 1), buffer.total)
    }

    private func setRight(_ r: Int) {
        let n = max(1, Int(window * buffer.rate))
        let lo = min(buffer.dropped + n, buffer.total)
        let clamped = min(max(r, lo), buffer.total)
        anchor = clamped >= buffer.total ? nil : clamped
    }

    private func draw(_ ctx: inout GraphicsContext, _ size: CGSize) {
        let plotH = size.height - Self.labelHeight
        let width = size.width
        let lineColor: Color = style == .ecg ? Color(red: 0.75, green: 0.1, blue: 0.1) : .accentColor
        let gridColor: Color = style == .ecg ? Color.red.opacity(0.18) : Color.secondary.opacity(0.18)
        guard buffer.rate > 0, !buffer.isEmpty, width > 2, plotH > 10 else {
            ctx.draw(Text("данных пока нет").font(.caption).foregroundStyle(.secondary),
                     at: CGPoint(x: width / 2, y: size.height / 2))
            return
        }
        let rate = buffer.rate
        let n = max(2, Int(window * rate))                 // точек в окне
        let r = right
        let l = r - n
        // кусок с запасом для вычитания скользящего среднего
        let w = max(1, Int((style == .ecg ? 0.75 : 1.0) * rate))
        let from = max(l - w, buffer.dropped)
        let to = min(r + w, buffer.total)
        guard to > from else { return }
        let raw = buffer.values[(from - buffer.dropped)..<(to - buffer.dropped)]
        let y = Self.detrended(raw, w: w)                  // y[k] — точка с номером from + k

        // масштаб по перцентилям видимой части: всплеск от движения не сплющивает сигнал
        var visible: [Float] = []
        let a = max(l, from) - from, b = min(r, to) - from
        if b > a {
            let stride = max(1, (b - a) / 4000)
            var k = a
            while k < b { if !y[k].isNaN { visible.append(y[k]) }; k += stride }
        }
        guard visible.count >= 2 else { return }
        visible.sort()
        let (pl, ph) = style == .ecg ? (0.002, 0.998) : (0.02, 0.98)
        let lo = visible[Int(Double(visible.count - 1) * pl)]
        let hi = visible[Int(Double(visible.count - 1) * ph)]
        let pad = max((hi - lo) * 0.12, style == .ecg ? 50 : 1)
        let vmin = lo - pad, vmax = hi + pad
        func py(_ v: Float) -> CGFloat {
            let t = CGFloat((min(max(v, vmin), vmax) - vmin) / (vmax - vmin))
            return plotH - t * plotH
        }
        func px(_ idx: Double) -> CGFloat { CGFloat((idx - Double(l)) / Double(n)) * width }

        // сетка времени и подписи «сколько секунд назад» от последней точки буфера
        let tick: Double = window <= 10 ? 1 : window <= 30 ? 5 : window <= 60 ? 10 : window <= 180 ? 30 : 60
        let newest = Double(buffer.total)
        var t = (Double(l) - newest) / rate
        t = (t / tick).rounded(.up) * tick
        var labels: [(x: CGFloat, text: String)] = []
        while t <= (Double(r) - newest) / rate + 1e-9 {
            let x = px(newest + t * rate)
            var p = Path(); p.move(to: CGPoint(x: x, y: 0)); p.addLine(to: CGPoint(x: x, y: plotH))
            ctx.stroke(p, with: .color(gridColor), lineWidth: 0.7)
            labels.append((x, Self.ago(-t)))
            t += tick
        }
        // подписи справа налево («сейчас» и свежие важнее); каждая целиком внутри графика,
        // а та, что задела бы уже нарисованную, пропускается
        var taken: [ClosedRange<CGFloat>] = []
        for (x, text) in labels.reversed() {
            let label = ctx.resolve(Text(text).font(.system(size: 9)).foregroundStyle(.secondary))
            let w = label.measure(in: CGSize(width: 200, height: Self.labelHeight)).width
            let x0 = min(max(x - w / 2, 0), max(width - w, 0))
            let span = (x0 - 4)...(x0 + w + 4)
            guard !taken.contains(where: { $0.overlaps(span) }) else { continue }
            taken.append(span)
            ctx.draw(label, at: CGPoint(x: x0, y: plotH + Self.labelHeight / 2), anchor: .leading)
        }
        if style == .ecg, window <= 10 {          // мелкая сетка 0.2 с, как на ленте ЭКГ
            var t2 = ((Double(l) - newest) / rate / 0.2).rounded(.up) * 0.2
            while t2 <= (Double(r) - newest) / rate {
                let x = px(newest + t2 * rate)
                var p = Path(); p.move(to: CGPoint(x: x, y: 0)); p.addLine(to: CGPoint(x: x, y: plotH))
                ctx.stroke(p, with: .color(gridColor.opacity(0.45)), lineWidth: 0.4)
                t2 += 0.2
            }
        }

        // линия или огибающая
        let cols = max(1, Int(width.rounded()))
        let perCol = Double(n) / Double(cols)
        var path = Path()
        var penDown = false
        if perCol <= 1.5 {
            for k in a..<b {
                let v = y[k]
                if v.isNaN { penDown = false; continue }
                let pt = CGPoint(x: px(Double(from + k)), y: py(v))
                if penDown { path.addLine(to: pt) } else { path.move(to: pt); penDown = true }
            }
        } else {
            for c in 0..<cols {
                let i0 = Int((Double(l) + Double(c) * perCol).rounded(.down)) - from
                let i1 = Int((Double(l) + Double(c + 1) * perCol).rounded(.down)) - from
                var mn = Float.infinity, mx = -Float.infinity
                var k = max(i0, 0)
                while k < min(i1, y.count) {
                    let v = y[k]
                    if !v.isNaN { mn = min(mn, v); mx = max(mx, v) }
                    k += 1
                }
                if mn > mx { penDown = false; continue }
                let x = CGFloat(c) + 0.5
                if penDown { path.addLine(to: CGPoint(x: x, y: py(mx))) } else { path.move(to: CGPoint(x: x, y: py(mx))); penDown = true }
                path.addLine(to: CGPoint(x: x, y: py(mn)))
            }
        }
        ctx.stroke(path, with: .color(lineColor), lineWidth: style == .ecg ? 1.1 : 1.4)

        if style == .ecg {   // размах окна в милливольтах (ЭКГ H10 — в микровольтах)
            let mv = Double(vmax - vmin) / 1000
            ctx.draw(Text(String(format: "по вертикали %.1f мВ", mv)).font(.system(size: 9)).foregroundStyle(.secondary),
                     at: CGPoint(x: 4, y: 2), anchor: .topLeading)
        }
    }

    /// Минус скользящее среднее за w точек (пустые точки не считаются): дрейф изолинии убран.
    private static func detrended(_ a: ArraySlice<Float>, w: Int) -> [Float] {
        let n = a.count
        var ps = [Double](repeating: 0, count: n + 1)
        var pc = [Int](repeating: 0, count: n + 1)
        var i = 0
        for v in a {
            ps[i + 1] = ps[i] + (v.isNaN ? 0 : Double(v))
            pc[i + 1] = pc[i] + (v.isNaN ? 0 : 1)
            i += 1
        }
        var out = [Float](repeating: .nan, count: n)
        var k = 0
        for v in a {
            if !v.isNaN {
                let lo = max(0, k - w / 2), hi = min(n, k + w / 2 + 1)
                let c = pc[hi] - pc[lo]
                if c > 0 { out[k] = v - Float((ps[hi] - ps[lo]) / Double(c)) }
            }
            k += 1
        }
        return out
    }

    private static func ago(_ seconds: Double) -> String {
        let s = Int(seconds.rounded())
        if s <= 0 { return "сейчас" }
        if s < 60 { return "−\(s) с" }
        return s % 60 == 0 ? "−\(s / 60) мин" : String(format: "−%d:%02d", s / 60, s % 60)
    }
}
