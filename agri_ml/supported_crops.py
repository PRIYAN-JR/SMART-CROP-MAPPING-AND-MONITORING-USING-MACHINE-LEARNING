"""Crop labels currently exposed by the application.

Archived datasets and original checkpoints are retained for provenance. The
application restricts predictions to these labels until the user requests a
different active crop set.
"""

ACTIVE_UAV_CROPS = ("Cotton", "Maize", "Pulses", "Rice", "Wheat")
ACTIVE_REVIEW_CROPS = ("Maize", "Pulses", "Rice", "Sugarcane", "Wheat")
ACTIVE_CROPS = ("Cotton", "Maize", "Pulses", "Rice", "Sugarcane", "Wheat")

