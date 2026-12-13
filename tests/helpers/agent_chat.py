from __future__ import annotations

from puripuly_heart.app.services.agent_chat.modules import MODULES
from puripuly_heart.core.diagnostics import DiagnosticHistory
from puripuly_heart.core.messages import ErrorDiagnostics

PRIVATE = "PRIVATE-CREDENTIAL-BODY-CONTENT-C:/Users/private"


def decision(route="work", effort="high"):
    return {
        "answers": [
            {"name": "effort", "type": "choice", "choice": effort},
            {"name": "route", "type": "choice", "choice": route},
        ]
    }


def selected_decision(*modules, relation="new", route="work", effort="high"):
    result = decision(route, effort)
    result["answers"].extend(
        {
            "name": f"context_{module}",
            "type": "choice",
            "choice": "include" if module in modules else "omit",
        }
        for module in MODULES[1:]
    )
    result["answers"].append({"name": "context_relation", "type": "choice", "choice": relation})
    return result


def failure(*, causes=()):
    return ErrorDiagnostics(
        component="translation_request",
        operation="translation_probe",
        code="provider.auth",
        category="auth",
        visibility="diagnostic_only",
        content_policy="metadata_only",
        status_code=403,
        retry_after_ms=None,
        fields={"provider": "openrouter", "body": PRIVATE, "path": PRIVATE},
        causes=causes,
    )


class HistorySink:
    def __init__(self, instance_id):
        self.history = DiagnosticHistory()
        self.history.bind_instance(instance_id)

    def emit_failure(self, diagnostic, **kwargs):
        return self.history.retain(diagnostic, **kwargs)[0]

    def diagnostic_history(self, arguments):
        return self.history.query(arguments)

    def diagnostic_health(self):
        return self.history.health()
