"""Flask web backend for SecureCert Analyzer."""

from flask import Flask, render_template, request

from cert_analyzer import analyze_certificate


app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    """Display the form and analyze submitted website certificates."""

    submitted_domain = ""
    form_error = None
    report = None

    if request.method == "POST":
        raw_domain = request.form.get("domain", "")
        submitted_domain = raw_domain.strip() if isinstance(raw_domain, str) else ""

        if not submitted_domain:
            form_error = (
                "Please enter a website domain name "
                "(for example, example.com)."
            )
        else:
            try:
                report = analyze_certificate(submitted_domain)

            except Exception:
                app.logger.exception(
                    "Unexpected error while analyzing %s",
                    submitted_domain,
                )
                form_error = (
                    "An unexpected error occurred while analyzing "
                    "the website. Please try again."
                )

    return render_template(
        "index.html",
        submitted_domain=submitted_domain,
        form_error=form_error,
        report=report,
    )


if __name__ == "__main__":
    # Debug mode is intended for local development only.
    app.run(debug=True)