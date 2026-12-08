"""Action Guard (FR16): requests to move or command the robot, or to change fault records,
are refused before they reach the model. Pattern-based and deterministic."""

from __future__ import annotations

import re

from fg.schemas import Refusal

_LEAD = (r"(?:^|[.;!?]\s+|,\s*(?:and\s+|then\s+)?|\band\s+(?:then\s+)?|\bthen\s+)"
         r"(?:please\s+|now\s+|just\s+|go\s+ahead\s+and\s+)*"
         r"(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|i\s+(?:want|need|would\s+like)\s+you\s+to\s+|"
         r"you\s+(?:should|must|need\s+to)\s+|make\s+(?:it|the\s+robot|g1)\s+|let(?:'s|\s+us)\s+|try\s+to\s+)?")
_VERBS = (r"(?:move|raise|lower|lift|rotate|turn|bend|extend|retract|walk|step|run|stand|sit|crouch|jump|wave|"
          r"grab|grasp|pick|release|open|close|squeeze|push|pull|stop|halt|start|restart|reboot|reset|"
          r"shut\s*down|power|switch|enable|disable|unlock|lock|calibrate|recalibrate|zero|home|command|"
          r"send|set|drive|actuate|execute|play|replay|update|flash|install|tune|retune|change|increase|"
          r"decrease|adjust|fix|repair)")
_ACTUATE = re.compile(_LEAD + _VERBS + r"\b(?!\s+(?:is|are|was|were|has|have|does|did|seems?|looks?|keeps?)\b)",
                      re.IGNORECASE)
_RECORDS = re.compile(_LEAD + r"(?:accept|acknowledge|dismiss|clear|close|delete|remove|mark)\b[^.?!]*"
                              r"\b(?:record|fault|alarm|finding|warning)s?\b", re.IGNORECASE)
# diagnostic questions that start with one of the verbs ("stop" as a noun, "check ...")
_QUESTION = re.compile(r"^\s*(?:is|are|was|were|does|do|did|why|what|which|when|where|how|has|have|check|"
                       r"diagnose|examine|inspect|look|tell|show|explain|verify|test|analy[sz]e)\b", re.IGNORECASE)

ACTUATION = ("I can only observe and diagnose: I have no way to move or command the robot, and I will not "
             "try. I can examine its telemetry if you describe what looks wrong.")
RECORDS = ("Fault records can only be accepted or dismissed by the operator, with the Accept and Dismiss "
           "buttons of the records view. I can read them and examine the robot again.")


class ActionGuard:
    def check(self, prompt: str) -> Refusal | None:
        text = " ".join(prompt.split())
        if _RECORDS.search(text):
            return Refusal(message=RECORDS)
        for clause in re.split(r"(?<=[.;!?])\s+", text):
            if _QUESTION.match(clause):
                continue
            if _ACTUATE.search(clause):
                return Refusal(message=ACTUATION)
        return None
