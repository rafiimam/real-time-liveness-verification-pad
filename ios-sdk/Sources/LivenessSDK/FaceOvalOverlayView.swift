import UIKit

/// Translucent mask with a circular cutout — sized so a full face fits (SecureCheck / Android parity).
final class FaceOvalOverlayView: UIView {
    enum BorderState {
        case idle
        case active
        case warning
        case success
        case fail
    }

    var borderState: BorderState = .idle {
        didSet { setNeedsDisplay() }
    }

    /// Bottom inset reserved for the action panel.
    var bottomReserve: CGFloat = 0 {
        didSet { setNeedsDisplay() }
    }

    private(set) var ovalBounds: CGRect = .zero

    override init(frame: CGRect) {
        super.init(frame: frame)
        isOpaque = false
        backgroundColor = .clear
        contentMode = .redraw
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        isOpaque = false
        backgroundColor = .clear
        contentMode = .redraw
    }

    override func draw(_ rect: CGRect) {
        guard let ctx = UIGraphicsGetCurrentContext() else { return }
        let w = bounds.width
        let h = bounds.height
        guard w > 0, h > 0 else { return }

        let topSafe: CGFloat = 72
        let bottomSafe = max(bottomReserve, 120)
        let availH = max(h - topSafe - bottomSafe, h * 0.45)

        var diameter = w * 0.86
        if diameter > availH * 0.92 { diameter = availH * 0.92 }
        if diameter > w * 0.92 { diameter = w * 0.92 }

        let cx = w / 2
        let cy = topSafe + availH * 0.48
        ovalBounds = CGRect(x: cx - diameter / 2, y: cy - diameter / 2, width: diameter, height: diameter)

        ctx.saveGState()
        ctx.setFillColor(UIColor(red: 7 / 255, green: 18 / 255, blue: 16 / 255, alpha: 0.70).cgColor)
        ctx.fill(bounds)
        ctx.setBlendMode(.clear)
        ctx.fillEllipse(in: ovalBounds)
        ctx.restoreGState()

        let border: UIColor
        let lineWidth: CGFloat
        switch borderState {
        case .idle:
            border = UIColor(red: 45 / 255, green: 212 / 255, blue: 168 / 255, alpha: 0.33)
            lineWidth = 3
        case .active:
            border = UIColor(red: 45 / 255, green: 212 / 255, blue: 168 / 255, alpha: 1)
            lineWidth = 3.5
        case .warning:
            border = UIColor(red: 240 / 255, green: 198 / 255, blue: 116 / 255, alpha: 1)
            lineWidth = 3.5
        case .success:
            border = UIColor(red: 61 / 255, green: 214 / 255, blue: 140 / 255, alpha: 1)
            lineWidth = 4
        case .fail:
            border = UIColor(red: 255 / 255, green: 107 / 255, blue: 107 / 255, alpha: 1)
            lineWidth = 4
        }
        ctx.setStrokeColor(border.cgColor)
        ctx.setLineWidth(lineWidth)
        ctx.strokeEllipse(in: ovalBounds)
    }
}
