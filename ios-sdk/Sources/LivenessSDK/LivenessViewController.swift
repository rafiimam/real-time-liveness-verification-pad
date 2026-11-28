import AVFoundation
import UIKit

/// Full-screen SecureCheck liveness UI (parity with Android SDK + mobile-web).
final class LivenessViewController: UIViewController, LiveWsClient.Listener {
    private enum Phase { case photo, streaming, result }

    private let request: LivenessRequest
    private let completion: (LivenessResult) -> Void

    private let previewView = PreviewContainerView()
    private let ovalOverlay = FaceOvalOverlayView()
    private let brandLabel = UILabel()
    private let accountLabel = UILabel()
    private let closeButton = UIButton(type: .system)
    private let guideLabel = UILabel()
    private let statusLabel = UILabel()
    private let progressView = UIProgressView(progressViewStyle: .bar)

    private let resultCard = UIView()
    private let resultTitleLabel = UILabel()
    private let resultCustomerLabel = UILabel()
    private let resultRowsLabel = UILabel()
    private let resultReasonsLabel = UILabel()
    private let tryAgainButton = UIButton(type: .system)
    private let doneButton = UIButton(type: .system)
    private let resultActions = UIStackView()
    private let panel = UIStackView()

    private var captureSession: AVCaptureSession?
    private var photoOutput: AVCapturePhotoOutput?
    private var videoOutput: AVCaptureVideoDataOutput?
    private let sessionQueue = DispatchQueue(label: "com.jamuna.liveness.camera")
    private let frameQueue = DispatchQueue(label: "com.jamuna.liveness.frames")

    private var wsClient: LiveWsClient?
    private var identityPrefetch: IdentityPrefetcher?
    private var photoBase64: String?
    private var phase: Phase = .photo
    private var streaming = false
    private var lastFrameSentMs: Int64 = 0
    private let frameIntervalMs: Int64 = 125
    private var maxFinishWorkItem: DispatchWorkItem?
    private var earlySecondsHint: Double = 4
    private var pendingResult: LivenessResult?
    private var finished = false

    private var lastGuidance: FaceGuideChecker.Guidance = .noFace
    private var pendingGuidance: FaceGuideChecker.Guidance?
    private var pendingSince: TimeInterval = 0
    private var consecutiveOkFrames = 0
    private var isCapturing = false
    private var latestSampleBuffer: CMSampleBuffer?

    // SecureCheck palette
    private let scBg = UIColor(red: 7 / 255, green: 18 / 255, blue: 16 / 255, alpha: 1)
    private let scPanel = UIColor(red: 10 / 255, green: 28 / 255, blue: 24 / 255, alpha: 0.82)
    private let scTop = UIColor(red: 15 / 255, green: 42 / 255, blue: 36 / 255, alpha: 1)
    private let scInk = UIColor(red: 242 / 255, green: 251 / 255, blue: 247 / 255, alpha: 1)
    private let scMuted = UIColor(red: 157 / 255, green: 181 / 255, blue: 171 / 255, alpha: 1)
    private let scAccent = UIColor(red: 45 / 255, green: 212 / 255, blue: 168 / 255, alpha: 1)
    private let scOk = UIColor(red: 61 / 255, green: 214 / 255, blue: 140 / 255, alpha: 1)
    private let scBad = UIColor(red: 255 / 255, green: 107 / 255, blue: 107 / 255, alpha: 1)
    private let scWarn = UIColor(red: 240 / 255, green: 198 / 255, blue: 116 / 255, alpha: 1)
    private let scAccentInk = UIColor(red: 4 / 255, green: 36 / 255, blue: 28 / 255, alpha: 1)

    init(request: LivenessRequest, completion: @escaping (LivenessResult) -> Void) {
        self.request = request
        self.completion = completion
        super.init(nibName: nil, bundle: nil)
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = scBg
        buildUI()
        brandLabel.text = request.navTitle?.isEmpty == false ? request.navTitle : "SecureCheck"
        accountLabel.text = "  A/C \(request.accountNumber)  "
        setStatus("Position your full face in the oval")
        hideResultUI()

        identityPrefetch = IdentityPrefetcher(baseUrl: request.baseUrl, apiKey: request.apiKey)
        identityPrefetch?.prefetchAsync(accountNumber: request.accountNumber)

        requestCameraAccess()
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        ovalOverlay.bottomReserve = panel.bounds.height + view.safeAreaInsets.bottom
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        if isBeingDismissed || isMovingFromParent {
            stopCamera()
        }
    }

    // MARK: - UI

    private func buildUI() {
        previewView.translatesAutoresizingMaskIntoConstraints = false
        ovalOverlay.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(previewView)
        view.addSubview(ovalOverlay)

        brandLabel.textColor = scInk
        brandLabel.font = .systemFont(ofSize: 17, weight: .heavy)

        accountLabel.textColor = scMuted
        accountLabel.font = .systemFont(ofSize: 11, weight: .bold)
        accountLabel.backgroundColor = UIColor.black.withAlphaComponent(0.35)
        accountLabel.layer.cornerRadius = 999
        accountLabel.layer.masksToBounds = true
        accountLabel.layer.borderWidth = 1
        accountLabel.layer.borderColor = UIColor.white.withAlphaComponent(0.12).cgColor

        closeButton.setTitle("✕", for: .normal)
        closeButton.setTitleColor(scInk, for: .normal)
        closeButton.titleLabel?.font = .systemFont(ofSize: 20, weight: .medium)
        closeButton.addTarget(self, action: #selector(closeTapped), for: .touchUpInside)

        let topBar = UIStackView(arrangedSubviews: [brandLabel, UIView(), accountLabel, closeButton])
        topBar.axis = .horizontal
        topBar.alignment = .center
        topBar.spacing = 10
        topBar.translatesAutoresizingMaskIntoConstraints = false
        topBar.isLayoutMarginsRelativeArrangement = true
        topBar.layoutMargins = UIEdgeInsets(top: 8, left: 16, bottom: 10, right: 16)
        topBar.backgroundColor = scTop
        view.addSubview(topBar)

        guideLabel.textColor = scWarn
        guideLabel.font = .systemFont(ofSize: 15, weight: .bold)
        guideLabel.textAlignment = .center
        guideLabel.numberOfLines = 2
        guideLabel.isHidden = true
        guideLabel.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(guideLabel)

        statusLabel.textColor = scInk
        statusLabel.font = .systemFont(ofSize: 15, weight: .bold)
        statusLabel.textAlignment = .center
        statusLabel.numberOfLines = 2

        progressView.progressTintColor = scAccent
        progressView.trackTintColor = UIColor.white.withAlphaComponent(0.15)
        progressView.isHidden = true
        progressView.heightAnchor.constraint(equalToConstant: 8).isActive = true

        configureResultCard()

        tryAgainButton.setTitle("Try again", for: .normal)
        tryAgainButton.setTitleColor(scInk, for: .normal)
        tryAgainButton.titleLabel?.font = .systemFont(ofSize: 15, weight: .semibold)
        tryAgainButton.layer.cornerRadius = 26
        tryAgainButton.layer.borderWidth = 1.5
        tryAgainButton.layer.borderColor = scAccent.withAlphaComponent(0.33).cgColor
        tryAgainButton.heightAnchor.constraint(equalToConstant: 52).isActive = true
        tryAgainButton.addTarget(self, action: #selector(tryAgainTapped), for: .touchUpInside)

        doneButton.setTitle("Done", for: .normal)
        doneButton.setTitleColor(scAccentInk, for: .normal)
        doneButton.titleLabel?.font = .systemFont(ofSize: 15, weight: .semibold)
        doneButton.backgroundColor = scAccent
        doneButton.layer.cornerRadius = 26
        doneButton.heightAnchor.constraint(equalToConstant: 52).isActive = true
        doneButton.addTarget(self, action: #selector(doneTapped), for: .touchUpInside)

        resultActions.axis = .horizontal
        resultActions.spacing = 8
        resultActions.distribution = .fillEqually
        resultActions.addArrangedSubview(tryAgainButton)
        resultActions.addArrangedSubview(doneButton)
        resultActions.isHidden = true

        panel.axis = .vertical
        panel.spacing = 12
        panel.translatesAutoresizingMaskIntoConstraints = false
        panel.isLayoutMarginsRelativeArrangement = true
        panel.layoutMargins = UIEdgeInsets(top: 14, left: 20, bottom: 20, right: 20)
        panel.backgroundColor = scPanel
        panel.addArrangedSubview(statusLabel)
        panel.addArrangedSubview(progressView)
        panel.addArrangedSubview(resultCard)
        panel.addArrangedSubview(resultActions)
        view.addSubview(panel)

        NSLayoutConstraint.activate([
            previewView.topAnchor.constraint(equalTo: topBar.bottomAnchor),
            previewView.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            previewView.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            previewView.bottomAnchor.constraint(equalTo: panel.topAnchor),

            ovalOverlay.topAnchor.constraint(equalTo: previewView.topAnchor),
            ovalOverlay.leadingAnchor.constraint(equalTo: previewView.leadingAnchor),
            ovalOverlay.trailingAnchor.constraint(equalTo: previewView.trailingAnchor),
            ovalOverlay.bottomAnchor.constraint(equalTo: previewView.bottomAnchor),

            topBar.topAnchor.constraint(equalTo: view.topAnchor),
            topBar.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            topBar.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            topBar.bottomAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor, constant: 44),

            guideLabel.topAnchor.constraint(equalTo: previewView.topAnchor, constant: 28),
            guideLabel.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 28),
            guideLabel.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -28),

            panel.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            panel.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            panel.bottomAnchor.constraint(equalTo: view.safeAreaLayoutGuide.bottomAnchor),
        ])
    }

    private func configureResultCard() {
        resultCard.translatesAutoresizingMaskIntoConstraints = false
        resultCard.backgroundColor = UIColor.black.withAlphaComponent(0.25)
        resultCard.layer.cornerRadius = 14
        resultCard.layer.borderWidth = 1
        resultCard.layer.borderColor = UIColor.white.withAlphaComponent(0.12).cgColor
        resultCard.isHidden = true

        resultTitleLabel.font = .systemFont(ofSize: 22, weight: .heavy)
        resultTitleLabel.textAlignment = .center

        resultCustomerLabel.font = .systemFont(ofSize: 13, weight: .regular)
        resultCustomerLabel.textColor = scMuted
        resultCustomerLabel.textAlignment = .center
        resultCustomerLabel.isHidden = true

        resultRowsLabel.font = .systemFont(ofSize: 13, weight: .regular)
        resultRowsLabel.textColor = UIColor(red: 232 / 255, green: 245 / 255, blue: 239 / 255, alpha: 1)
        resultRowsLabel.numberOfLines = 0

        resultReasonsLabel.font = .systemFont(ofSize: 12, weight: .regular)
        resultReasonsLabel.textColor = scWarn
        resultReasonsLabel.numberOfLines = 0
        resultReasonsLabel.isHidden = true

        let stack = UIStackView(arrangedSubviews: [
            resultTitleLabel, resultCustomerLabel, resultRowsLabel, resultReasonsLabel,
        ])
        stack.axis = .vertical
        stack.spacing = 8
        stack.translatesAutoresizingMaskIntoConstraints = false
        resultCard.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.topAnchor.constraint(equalTo: resultCard.topAnchor, constant: 14),
            stack.leadingAnchor.constraint(equalTo: resultCard.leadingAnchor, constant: 14),
            stack.trailingAnchor.constraint(equalTo: resultCard.trailingAnchor, constant: -14),
            stack.bottomAnchor.constraint(equalTo: resultCard.bottomAnchor, constant: -14),
        ])
    }

    // MARK: - Camera

    private func requestCameraAccess() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            startCamera()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async {
                    if granted { self?.startCamera() }
                    else { self?.finishWith(.error(message: "Camera permission denied")) }
                }
            }
        default:
            finishWith(.error(message: "Camera permission denied"))
        }
    }

    private func startCamera() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            let session = AVCaptureSession()
            session.beginConfiguration()
            // Prefer stable 720p over .high — some devices emit tall soft JPEGs
            // that trip the server blur gate before models even run.
            if session.canSetSessionPreset(.hd1280x720) {
                session.sessionPreset = .hd1280x720
            } else {
                session.sessionPreset = .high
            }

            let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front)
                ?? AVCaptureDevice.default(for: .video)
            guard let device,
                  let input = try? AVCaptureDeviceInput(device: device),
                  session.canAddInput(input) else {
                DispatchQueue.main.async {
                    self.finishWith(.error(message: "Cannot open camera"))
                }
                return
            }
            session.addInput(input)

            let photo = AVCapturePhotoOutput()
            if session.canAddOutput(photo) { session.addOutput(photo) }
            self.photoOutput = photo

            let video = AVCaptureVideoDataOutput()
            video.alwaysDiscardsLateVideoFrames = true
            video.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
            video.setSampleBufferDelegate(self, queue: self.frameQueue)
            if session.canAddOutput(video) { session.addOutput(video) }
            if let conn = video.connection(with: .video) {
                if conn.isVideoMirroringSupported { conn.isVideoMirrored = true }
                if conn.isVideoOrientationSupported { conn.videoOrientation = .portrait }
            }
            self.videoOutput = video

            session.commitConfiguration()
            self.captureSession = session
            DispatchQueue.main.async { self.previewView.attach(session: session) }
            session.startRunning()
        }
    }

    private func stopCamera() {
        sessionQueue.async { [weak self] in
            self?.captureSession?.stopRunning()
        }
    }

    // MARK: - Actions

    @objc private func closeTapped() {
        if phase == .result {
            finishWith(pendingResult ?? .cancelled)
        } else {
            finishWith(.cancelled)
        }
    }

    @objc private func doneTapped() {
        finishWith(pendingResult ?? .cancelled)
    }

    @objc private func tryAgainTapped() {
        resetForRetry()
    }

    private func takeReferencePhoto() {
        guard lastGuidance == .ok else {
            setStatus("Align your face first")
            return
        }
        isCapturing = true
        setStatus("Capturing…")

        if let buffer = latestSampleBuffer,
           let b64 = FrameEncoder.jpegBase64(from: buffer, quality: 0.85, maxWidth: 960) {
            photoBase64 = b64
            setStatus("Photo saved. Starting live check…")
            beginLiveStream(photoB64: b64)
            return
        }

        guard let photoOutput else {
            isCapturing = false
            setStatus("Capture failed — retrying…")
            retryCaptureSoon()
            return
        }
        photoOutput.capturePhoto(with: AVCapturePhotoSettings(), delegate: self)
    }

    private func retryCaptureSoon() {
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.0) { [weak self] in
            guard let self, self.phase == .photo, !self.isCapturing, self.lastGuidance == .ok else { return }
            self.takeReferencePhoto()
        }
    }

    private func beginLiveStream(photoB64: String) {
        phase = .streaming
        isCapturing = false
        hideResultUI()
        progressView.isHidden = false
        progressView.progress = 0.05
        ovalOverlay.borderState = .active
        showGuide("Hold still — finishing as soon as it’s ready")
        setStatus("Connecting…")

        wsClient?.closeQuietly()
        let client = LiveWsClient(baseUrl: request.baseUrl, apiKey: request.apiKey, listener: self)
        wsClient = client
        client.connectAndStart(
            accountNumber: request.accountNumber,
            photoJpegBase64: photoB64,
            transactionAmount: request.transactionAmount,
            transactionId: request.transactionId
        )
    }

    // MARK: - WS Listener

    func onReady(sessionId: String, nonce: String, earlySeconds: Double, maxSeconds: Double) {
        DispatchQueue.main.async {
            self.earlySecondsHint = earlySeconds
            self.setStatus("Recording live…")
            self.showGuide("Keep your face in the oval")
            self.streaming = true
            self.maxFinishWorkItem?.cancel()
            let work = DispatchWorkItem { [weak self] in
                guard let self, self.phase == .streaming else { return }
                self.setStatus("Wrapping up…")
                self.streaming = false
                self.wsClient?.sendEnd()
            }
            self.maxFinishWorkItem = work
            DispatchQueue.main.asyncAfter(deadline: .now() + max(4, maxSeconds), execute: work)
        }
    }

    func onProgress(frames: Int, canFinish: Bool, elapsedMs: Int64) {
        DispatchQueue.main.async {
            guard self.phase == .streaming else { return }
            let earlyMs = max(1.0, self.earlySecondsHint * 1000)
            if canFinish {
                self.progressView.progress = 0.92
                self.setStatus("Almost done…")
                self.showGuide(nil)
                if self.streaming {
                    self.streaming = false
                    self.maxFinishWorkItem?.cancel()
                    self.setStatus("Checking…")
                }
            } else {
                let pct = min(0.90, max(0.05, 0.05 + Float(elapsedMs) / Float(earlyMs) * 0.85))
                self.progressView.progress = pct
                let remain = max(0, (earlyMs - Double(elapsedMs)) / 1000.0)
                let countdown = remain > 0.4 ? "\(max(1, Int(remain)))s" : "Almost…"
                self.setStatus("Live · \(frames) frames · \(countdown)")
            }
        }
    }

    func onStatus(message: String) {
        DispatchQueue.main.async {
            self.setStatus(message.isEmpty ? "Checking…" : message)
            self.progressView.progress = 0.96
        }
    }

    func onResult(json: [String: Any]) {
        DispatchQueue.main.async {
            self.streaming = false
            self.clearTimers()
            self.wsClient?.closeQuietly()
            self.wsClient = nil
            self.progressView.progress = 1
            let result = self.parseResult(json)
            self.pendingResult = result
            self.showResultUI(result)
        }
    }

    func onError(message: String) {
        DispatchQueue.main.async {
            guard self.phase != .result else { return }
            self.streaming = false
            self.clearTimers()
            self.pendingResult = .error(message: message)
            self.showResultUI(.error(message: message))
        }
    }

    // MARK: - Result UI

    private func showResultUI(_ result: LivenessResult) {
        phase = .result
        progressView.isHidden = true
        resultCard.isHidden = false
        resultActions.isHidden = false

        switch result {
        case let .approved(_, _, liveness, reasons, _, _, nid, cbs, nidVerified, customer, _, _):
            ovalOverlay.borderState = .success
            resultTitleLabel.text = "APPROVED"
            resultTitleLabel.textColor = scOk
            setStatus("All set.")
            showGuide("You’re verified")
            resultCustomerLabel.isHidden = (customer ?? "").isEmpty
            resultCustomerLabel.text = customer
            resultRowsLabel.text = buildMatchRows(nid: nid, cbs: cbs, live: liveness, nidVerified: nidVerified)
            resultReasonsLabel.isHidden = reasons.isEmpty
            resultReasonsLabel.text = "Reasons: \(reasons.joined(separator: ", "))"
            tryAgainButton.isHidden = true

        case let .rejected(_, _, liveness, reasons, _, message, _, nid, cbs, nidVerified, customer, _, _):
            ovalOverlay.borderState = .fail
            resultTitleLabel.text = "REJECTED"
            resultTitleLabel.textColor = scBad
            setStatus(friendlyRejectStatus(reasons))
            showGuide("Could not verify")
            resultCustomerLabel.isHidden = (customer ?? "").isEmpty
            resultCustomerLabel.text = customer
            resultRowsLabel.text = buildMatchRows(nid: nid, cbs: cbs, live: liveness, nidVerified: nidVerified)
            resultReasonsLabel.isHidden = false
            let reasonText = reasons.isEmpty ? (message ?? "Rejected") : reasons.joined(separator: ", ")
            resultReasonsLabel.text = "Reasons: \(reasonText)"
            tryAgainButton.isHidden = false

        case .error(let message):
            ovalOverlay.borderState = .fail
            resultTitleLabel.text = "FAILED"
            resultTitleLabel.textColor = scBad
            setStatus(message)
            showGuide("Something went wrong")
            resultCustomerLabel.isHidden = true
            resultRowsLabel.text = message
            resultReasonsLabel.isHidden = true
            tryAgainButton.isHidden = false

        case .cancelled:
            finishWith(result)
        }
    }

    private func hideResultUI() {
        resultCard.isHidden = true
        resultActions.isHidden = true
        tryAgainButton.isHidden = false
    }

    private func resetForRetry() {
        clearTimers()
        streaming = false
        wsClient?.closeQuietly()
        wsClient = nil
        pendingResult = nil
        photoBase64 = nil
        phase = .photo
        isCapturing = false
        lastGuidance = .noFace
        pendingGuidance = nil
        consecutiveOkFrames = 0
        finished = false
        hideResultUI()
        progressView.isHidden = true
        progressView.progress = 0
        ovalOverlay.borderState = .idle
        showGuide(nil)
        setStatus("Position your full face in the oval")
        identityPrefetch = IdentityPrefetcher(baseUrl: request.baseUrl, apiKey: request.apiKey)
        identityPrefetch?.prefetchAsync(accountNumber: request.accountNumber)
    }

    private func friendlyRejectStatus(_ reasons: [String]) -> String {
        let joined = reasons.joined(separator: " ").uppercased()
        if joined.contains("SCREEN") {
            return "Screen replay detected — try again with a live face."
        }
        if joined.contains("QUALITY") {
            return "Hold steady — face was too soft/blurry. Better light, then retry."
        }
        if joined.contains("IDENTITY") {
            return "Face did not match bank records."
        }
        if joined.contains("TEMPORAL") || joined.contains("SPATIAL") {
            return "Liveness check failed — hold still and retry."
        }
        return "Try again with better lighting."
    }

    private func buildMatchRows(nid: Bool?, cbs: Bool?, live: Bool?, nidVerified: Bool?) -> String {
        func yn(_ v: Bool?) -> String {
            switch v {
            case true?: return "yes"
            case false?: return "no"
            case nil: return "n/a"
            }
        }
        var lines = [
            "Face matched against NID: \(yn(nid))",
            "Face matched against CBS / account: \(yn(cbs))",
            "Liveness: \(yn(live))",
        ]
        if let nidVerified {
            lines.append("NID name verified: \(yn(nidVerified))")
        }
        return lines.joined(separator: "\n")
    }

    // MARK: - Helpers

    private func parseResult(_ json: [String: Any]) -> LivenessResult {
        let approved = json["is_approved"] as? Bool ?? false
        let sessionId = json["session_id"] as? String
        let faceMatch = json["face_match"] as? Bool
        let liveness = json["liveness"] as? Bool
        let nidPhotoMatch = json["nid_photo_match"] as? Bool
        let accountPhotoMatch = json["account_photo_match"] as? Bool
        let nidVerified = json["nid_verified"] as? Bool
        let customerName = json["customer_name"] as? String
        let faceMatchProvider = json["face_match_provider"] as? String
        let cbsFacesDetected = json["cbs_faces_detected"] as? Int
        let reasons = (json["reason_codes"] as? [String]) ?? []
        let trust = json["capture_trust"] as? String
        let raw: String?
        if let data = try? JSONSerialization.data(withJSONObject: json),
           let s = String(data: data, encoding: .utf8) {
            raw = s
        } else {
            raw = nil
        }

        if approved {
            return .approved(
                sessionId: sessionId,
                faceMatch: faceMatch,
                liveness: liveness,
                reasonCodes: reasons,
                captureTrust: trust,
                rawJson: raw,
                nidPhotoMatch: nidPhotoMatch,
                accountPhotoMatch: accountPhotoMatch,
                nidVerified: nidVerified,
                customerName: customerName,
                faceMatchProvider: faceMatchProvider,
                cbsFacesDetected: cbsFacesDetected
            )
        }
        let message = reasons.isEmpty ? "Rejected" : reasons.joined(separator: ", ")
        return .rejected(
            sessionId: sessionId,
            faceMatch: faceMatch,
            liveness: liveness,
            reasonCodes: reasons,
            captureTrust: trust,
            message: message,
            rawJson: raw,
            nidPhotoMatch: nidPhotoMatch,
            accountPhotoMatch: accountPhotoMatch,
            nidVerified: nidVerified,
            customerName: customerName,
            faceMatchProvider: faceMatchProvider,
            cbsFacesDetected: cbsFacesDetected
        )
    }

    private func finishWith(_ result: LivenessResult) {
        guard !finished else { return }
        finished = true
        streaming = false
        clearTimers()
        wsClient?.closeQuietly()
        wsClient = nil
        stopCamera()
        dismiss(animated: true) { [completion] in
            completion(result)
        }
    }

    private func clearTimers() {
        maxFinishWorkItem?.cancel()
        maxFinishWorkItem = nil
    }

    private func showGuide(_ text: String?) {
        if let text, !text.isEmpty {
            guideLabel.text = text
            guideLabel.isHidden = false
        } else {
            guideLabel.text = nil
            guideLabel.isHidden = true
        }
    }

    private func setStatus(_ text: String) {
        statusLabel.text = text
    }

    private func updateGuidanceUi(_ guidance: FaceGuideChecker.Guidance) {
        guard phase != .result else { return }
        if let msg = FaceGuideChecker.message(guidance) {
            showGuide(msg)
            ovalOverlay.borderState = .warning
        } else {
            showGuide(nil)
            ovalOverlay.borderState = phase == .streaming ? .active : .idle
            if phase == .photo && !isCapturing {
                takeReferencePhoto()
            }
        }
    }

    private func detectFaceBox(from sampleBuffer: CMSampleBuffer) -> FaceGuideChecker.FaceBox? {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return nil }
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        guard w > 0, h > 0,
              let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let ptr = base.assumingMemoryBound(to: UInt8.self)

        let oval = ovalOverlay.ovalBounds
        let vw = ovalOverlay.bounds.width
        let vh = ovalOverlay.bounds.height
        guard vw > 0, vh > 0 else { return nil }

        // Search around oval (mirrored preview)
        let searchCx = 1 - (oval.midX / vw)
        let searchCy = oval.midY / vh
        let searchW = min(0.95, (oval.width / vw) * 1.6)
        let searchH = min(0.95, (oval.height / vh) * 1.6)
        let halfW = searchW / 2
        let halfH = searchH / 2
        let xMin = Int(max(0, (searchCx - halfW)) * CGFloat(w))
        let xMax = Int(min(1, (searchCx + halfW)) * CGFloat(w))
        let yMin = Int(max(0, (searchCy - halfH)) * CGFloat(h))
        let yMax = Int(min(1, (searchCy + halfH)) * CGFloat(h))
        guard xMax > xMin, yMax > yMin else { return nil }

        let gridCols = 8
        let gridRows = 10
        let cellW = max(1, (xMax - xMin) / gridCols)
        let cellH = max(1, (yMax - yMin) / gridRows)
        var totalLum: Int64 = 0
        var sumX: Int64 = 0
        var sumY: Int64 = 0
        var brightCells = 0

        for r in 0..<gridRows {
            for c in 0..<gridCols {
                let px = xMin + c * cellW + cellW / 2
                let py = yMin + r * cellH + cellH / 2
                let offset = py * bytesPerRow + px * 4
                guard offset + 2 < bytesPerRow * h else { continue }
                let b = Int64(ptr[offset])
                let g = Int64(ptr[offset + 1])
                let rCh = Int64(ptr[offset + 2])
                let lum = (rCh + g + b) / 3
                if lum > 90 {
                    totalLum += lum
                    sumX += lum * Int64(px)
                    sumY += lum * Int64(py)
                    brightCells += 1
                }
            }
        }

        let totalCells = gridCols * gridRows
        guard brightCells >= Int(Double(totalCells) * 0.5), totalLum >= 700 else { return nil }

        let cx = CGFloat(sumX) / CGFloat(totalLum) / CGFloat(w)
        let cy = CGFloat(sumY) / CGFloat(totalLum) / CGFloat(h)
        let approxFaceW = (CGFloat(brightCells) / CGFloat(totalCells)) * 1.8
        let approxFaceH = approxFaceW * 1.3

        return FaceGuideChecker.FaceBox(
            centerX: 1 - cx,
            centerY: cy,
            width: min(max(approxFaceW, 0.05), 0.95),
            height: min(max(approxFaceH, 0.05), 0.95)
        )
    }
}

// MARK: - Video frames

extension LivenessViewController: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        latestSampleBuffer = sampleBuffer
        let nowMs = Int64(Date().timeIntervalSince1970 * 1000)
        let now = Date().timeIntervalSince1970

        if phase == .photo || phase == .streaming {
            let faceBox = detectFaceBox(from: sampleBuffer)
            let oval = ovalOverlay.ovalBounds
            let vw = ovalOverlay.bounds.width
            let vh = ovalOverlay.bounds.height
            if vw > 0, vh > 0 {
                let guidance = FaceGuideChecker.check(
                    faceBox: faceBox,
                    ovalBounds: oval,
                    viewWidth: vw,
                    viewHeight: vh
                )
                if guidance == .ok { consecutiveOkFrames += 1 } else { consecutiveOkFrames = 0 }
                if guidance != pendingGuidance {
                    pendingGuidance = guidance
                    pendingSince = now
                }
                let hold = guidance == .ok ? 0.9 : 0.15
                let okStable = guidance != .ok || consecutiveOkFrames >= 12
                if guidance != lastGuidance, now - pendingSince >= hold, okStable {
                    lastGuidance = guidance
                    DispatchQueue.main.async { self.updateGuidanceUi(guidance) }
                }
            }
        }

        if streaming, phase == .streaming, nowMs - lastFrameSentMs >= frameIntervalMs {
            lastFrameSentMs = nowMs
            if let b64 = FrameEncoder.jpegBase64(from: sampleBuffer, quality: 0.82, maxWidth: 640) {
                wsClient?.sendFrame(jpegBase64: b64, ts: nowMs)
            }
        }
    }
}

// MARK: - Photo capture fallback

extension LivenessViewController: AVCapturePhotoCaptureDelegate {
    func photoOutput(
        _ output: AVCapturePhotoOutput,
        didFinishProcessingPhoto photo: AVCapturePhoto,
        error: Error?
    ) {
        if let error {
            DispatchQueue.main.async {
                self.isCapturing = false
                self.setStatus("Capture error: \(error.localizedDescription)")
                self.retryCaptureSoon()
            }
            return
        }
        guard let data = photo.fileDataRepresentation(),
              let image = UIImage(data: data),
              let b64 = FrameEncoder.jpegBase64(from: image, quality: 0.85, maxWidth: 960) else {
            DispatchQueue.main.async {
                self.isCapturing = false
                self.setStatus("Capture failed — retrying…")
                self.retryCaptureSoon()
            }
            return
        }
        DispatchQueue.main.async {
            self.photoBase64 = b64
            self.setStatus("Photo saved. Starting live check…")
            self.beginLiveStream(photoB64: b64)
        }
    }
}

// MARK: - Preview (aspect-fit, no digital zoom crop)

final class PreviewContainerView: UIView {
    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }

    private var videoLayer: AVCaptureVideoPreviewLayer {
        layer as! AVCaptureVideoPreviewLayer
    }

    func attach(session: AVCaptureSession) {
        videoLayer.session = session
        videoLayer.videoGravity = .resizeAspect
    }
}
