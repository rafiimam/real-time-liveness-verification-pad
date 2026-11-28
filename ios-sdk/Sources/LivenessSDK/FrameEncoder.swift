import UIKit
import AVFoundation

enum FrameEncoder {
    /// Stream frames: keep enough resolution/quality for screen-replay cues
    /// (moiré / refresh) while staying light for mobile upload — matches Android.
    static func jpegBase64(from image: UIImage, quality: CGFloat = 0.80, maxWidth: CGFloat = 640) -> String? {
        let scaled = scaleDown(image, maxWidth: maxWidth)
        guard let data = scaled.jpegData(compressionQuality: quality) else { return nil }
        return data.base64EncodedString(options: [])
    }

    static func jpegBase64(
        from sampleBuffer: CMSampleBuffer,
        quality: CGFloat = 0.80,
        maxWidth: CGFloat = 640
    ) -> String? {
        guard let image = uiImage(from: sampleBuffer) else { return nil }
        return jpegBase64(from: image, quality: quality, maxWidth: maxWidth)
    }

    static func uiImage(from sampleBuffer: CMSampleBuffer) -> UIImage? {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return nil }
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        let context = CIContext(options: nil)
        guard let cgImage = context.createCGImage(ciImage, from: ciImage.extent) else { return nil }
        return UIImage(cgImage: cgImage, scale: 1, orientation: .leftMirrored)
    }

    private static func scaleDown(_ image: UIImage, maxWidth: CGFloat) -> UIImage {
        // Use pixel dimensions (cgImage), not point size — Retina scale can
        // make UIImage.size look already-small while the JPEG is still 2x+.
        let pxW = CGFloat(image.cgImage?.width ?? Int(image.size.width * image.scale))
        let pxH = CGFloat(image.cgImage?.height ?? Int(image.size.height * image.scale))
        let longSide = max(pxW, pxH)
        guard longSide > maxWidth else { return image }
        let ratio = maxWidth / longSide
        let size = CGSize(width: max(1, pxW * ratio), height: max(1, pxH * ratio))
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1
        let renderer = UIGraphicsImageRenderer(size: size, format: format)
        return renderer.image { _ in
            image.draw(in: CGRect(origin: .zero, size: size))
        }
    }
}
