import UIKit
import LivenessSDK

/// Customer-facing sample: account number only.
/// API base URL + key live in `SampleConfig` (never shown in UI) — same pattern as Android BuildConfig / web VITE_API_KEY.
enum SampleConfig {
    // Change these for your environment; do not surface in the UI.
    static let apiBaseUrl = "https://your-liveness-api.example.com"
    static let apiKey = "liveness-pilot-key"
}

final class SampleViewController: UIViewController {
    private let brandLabel = UILabel()
    private let subtitleLabel = UILabel()
    private let accountField = UITextField()
    private let startButton = UIButton(type: .system)
    private let hintLabel = UILabel()
    private let resultLabel = UILabel()

    private let scBg = UIColor(red: 7 / 255, green: 18 / 255, blue: 16 / 255, alpha: 1)
    private let scInk = UIColor(red: 242 / 255, green: 251 / 255, blue: 247 / 255, alpha: 1)
    private let scMuted = UIColor(red: 157 / 255, green: 181 / 255, blue: 171 / 255, alpha: 1)
    private let scAccent = UIColor(red: 45 / 255, green: 212 / 255, blue: 168 / 255, alpha: 1)
    private let scAccentInk = UIColor(red: 4 / 255, green: 36 / 255, blue: 28 / 255, alpha: 1)
    private let scOk = UIColor(red: 61 / 255, green: 214 / 255, blue: 140 / 255, alpha: 1)
    private let scBad = UIColor(red: 255 / 255, green: 107 / 255, blue: 107 / 255, alpha: 1)

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = scBg
        buildUI()
    }

    private func buildUI() {
        brandLabel.text = "SecureCheck"
        brandLabel.textColor = scInk
        brandLabel.font = .systemFont(ofSize: 22, weight: .heavy)

        subtitleLabel.text = "We’ll verify your face against your bank records."
        subtitleLabel.textColor = scMuted
        subtitleLabel.font = .systemFont(ofSize: 14)
        subtitleLabel.numberOfLines = 0

        accountField.placeholder = "Account number"
        accountField.keyboardType = .numberPad
        accountField.textColor = scInk
        accountField.tintColor = scAccent
        accountField.backgroundColor = UIColor.white.withAlphaComponent(0.06)
        accountField.layer.cornerRadius = 14
        accountField.layer.borderWidth = 1
        accountField.layer.borderColor = scAccent.withAlphaComponent(0.45).cgColor
        accountField.leftView = UIView(frame: CGRect(x: 0, y: 0, width: 14, height: 1))
        accountField.leftViewMode = .always
        accountField.attributedPlaceholder = NSAttributedString(
            string: "Account number",
            attributes: [.foregroundColor: scMuted]
        )
        accountField.heightAnchor.constraint(equalToConstant: 52).isActive = true
        accountField.addTarget(self, action: #selector(accountEdited), for: .editingChanged)

        startButton.setTitle("Continue to liveness", for: .normal)
        startButton.setTitleColor(scAccentInk, for: .normal)
        startButton.titleLabel?.font = .systemFont(ofSize: 16, weight: .semibold)
        startButton.backgroundColor = scAccent
        startButton.layer.cornerRadius = 28
        startButton.heightAnchor.constraint(equalToConstant: 56).isActive = true
        startButton.addTarget(self, action: #selector(start), for: .touchUpInside)

        hintLabel.text = "Enter your account number to continue"
        hintLabel.textColor = scMuted
        hintLabel.font = .systemFont(ofSize: 12)
        hintLabel.textAlignment = .center

        resultLabel.numberOfLines = 0
        resultLabel.textAlignment = .center
        resultLabel.font = .systemFont(ofSize: 13)
        resultLabel.isHidden = true

        let stack = UIStackView(arrangedSubviews: [
            brandLabel, subtitleLabel, accountField, startButton, hintLabel, resultLabel,
        ])
        stack.axis = .vertical
        stack.spacing = 14
        stack.setCustomSpacing(28, after: subtitleLabel)
        stack.setCustomSpacing(20, after: accountField)
        stack.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(stack)

        NSLayoutConstraint.activate([
            stack.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor, constant: 28),
            stack.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 20),
            stack.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -20),
        ])
    }

    @objc private func accountEdited() {
        let digits = (accountField.text ?? "").filter(\.isNumber)
        if accountField.text != digits {
            accountField.text = digits
        }
    }

    @objc private func start() {
        let account = (accountField.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !account.isEmpty else {
            hintLabel.text = "Please enter your account number"
            hintLabel.textColor = scBad
            return
        }
        hintLabel.text = "Enter your account number to continue"
        hintLabel.textColor = scMuted

        let request = LivenessRequest(
            baseUrl: SampleConfig.apiBaseUrl,
            apiKey: SampleConfig.apiKey,
            accountNumber: account,
            navTitle: "SecureCheck"
        )
        LivenessSDK.present(from: self, request: request) { [weak self] result in
            guard let self else { return }
            self.resultLabel.isHidden = false
            switch result {
            case .approved(_, _, _, let codes, _, _, _, _, _, let name, _, _):
                self.resultLabel.textColor = self.scOk
                self.resultLabel.text = "APPROVED · \(name ?? "") · \(codes.joined(separator: ", "))"
            case .rejected(_, _, _, let codes, _, let message, _, _, _, _, _, _):
                self.resultLabel.textColor = self.scBad
                self.resultLabel.text = "REJECTED · \(message ?? "") · \(codes.joined(separator: ", "))"
            case .error(let message):
                self.resultLabel.textColor = self.scBad
                self.resultLabel.text = "ERROR · \(message)"
            case .cancelled:
                self.resultLabel.textColor = self.scMuted
                self.resultLabel.text = "Cancelled"
            }
        }
    }
}
