"""WHO IMCI rules used by the engine (classification only; treatment is left to the local protocol)."""

# General danger signs (IMCI): any one means severe illness -> urgent referral.
GENERAL_DANGER_SIGNS = {"unable_to_drink_or_breastfeed", "vomits_everything", "convulsions",
                        "lethargic_or_unconscious", "stridor", "cyanosis"}
PNEUMONIA_SIGNS = {"chest_indrawing"}
# Severe pneumonia signs beyond the general danger signs (Kenya MOH Basic Paediatric Protocols 2022; WHO IMCI 2014
# pulse oximetry): grunting, and oxygen saturation below 90% where a pulse oximeter is available. Refer urgently.
SEVERE_PNEUMONIA_SIGNS = {"grunting", "low_oxygen"}
SPO2_REFER_BELOW = 90
# Young infant (under 2 months) signs of very severe disease / possible serious bacterial infection (WHO IMCI 2014,
# young infant chart): not feeding well, movement only when stimulated, fever 37.5 C or more or temperature below
# 35.5 C. They count only under 2 months; convulsions, fast breathing (60+) and chest indrawing are handled elsewhere.
YOUNG_INFANT_SIGNS = {"not_feeding_well", "moves_only_when_stimulated", "abnormal_temperature"}
YOUNG_INFANT_MONTHS = 2


def oxygen_low(spo2):
    """True when a pulse-oximeter reading is below the referral cut-off, False when not, None when not measured."""
    if spo2 is None:
        return None
    return spo2 < SPO2_REFER_BELOW


def fast_breathing_cutoff(age_months):
    """Breaths per minute at or above which breathing is 'fast' for the child's age."""
    if age_months is None:
        return None
    if age_months < 2:
        return 60
    if age_months < 12:
        return 50
    if age_months < 60:
        return 40
    return 30   # not an IMCI band (IMCI covers under-5s); general paediatric guide for 5+ years


def is_fast_breathing(age_months, breaths_per_minute):
    """True / False, or None when the breathing rate or age was not given."""
    cutoff = fast_breathing_cutoff(age_months)
    if cutoff is None or breaths_per_minute is None:
        return None
    return breaths_per_minute >= cutoff
