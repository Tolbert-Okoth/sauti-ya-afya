"""Health-worker prompts: short questions or actions shown beside the IMCI result.

A prompt never changes the IMCI classification, the risk colour or a referral, and never names a disease as the
child's diagnosis. Each prompt has one action, its IMCI or evidence reason, a source and whether held-out data backs
it. Wording, order and rules follow the prompt research doc ("SautiYaAfya health-worker prompts: research for an
institutional-grade system", Dec 2026). The Kiswahili lines are drafts until a Kenyan clinician and translator
check them.

Settings (prompts_config.json, overridable by environment):
- enabled: per-prompt off switch. PROMPTS_OFF="id1,id2" turns more off; coughing_fits is off until it has
  whooping-cough evidence.
- max_shown: at most this many prompts are shown per visit (3); the rest are returned as not shown.
- cough_days_threshold: 14 (WHO IMCI 2014) or 30 (older high-HIV chart booklets); PROMPTS_COUGH_DAYS overrides.
"""
import json
import os
from pathlib import Path

CONFIG_PATH = Path(__file__).with_name("prompts_config.json")
NOTE = "These prompts add questions; they do not change the IMCI classification, the risk colour or a referral."
ALLOWED_COUGH_DAYS = (14, 30)

IMCI_2014 = "WHO IMCI chart booklet 2014"
BPP_2022 = "Kenya Basic Paediatric Protocols, 5th ed., 2022"

# Priority order = list order (1 shown first). validated: held-out evidence or a plain guideline rule backs it today.
CATALOGUE = [
    {"id": "stridor_listen", "group": "lung",
     "text": "Listen for a harsh noise on breathing in while the child is calm. If you hear it, this is an IMCI "
             "danger sign.",
     "text_sw": "Sikiliza sauti kali mtoto anapovuta pumzi akiwa ametulia. Ukiisikia, hii ni dalili ya hatari ya IMCI.",
     "why": "IMCI: stridor in a calm child is a general danger sign and needs urgent referral.",
     "why_sw": "IMCI: sauti kali ya kuvuta pumzi kwa mtoto aliyetulia ni dalili ya hatari na inahitaji rufaa ya haraka.",
     "source": f"{IMCI_2014}; {BPP_2022}",
     "validated": False,
     "validation_note": "Stridor detector checked on 1 held-out child with stridor; what you hear decides."},
    {"id": "record_again_chest", "group": "recording",
     "text": "This recording could not be used. Record this spot again, with the phone still and the room quiet.",
     "text_sw": "Rekodi hii haikutumika. Rekodi sehemu hii tena, simu ikiwa imetulia na chumba kimya.",
     "why": "A spot that could not be analysed gives no lung-sound result.",
     "why_sw": "Sehemu ambayo haikuchambuliwa haitoi matokeo ya sauti za mapafu.",
     "source": "SautiYaAfya recording checks (silence, distortion, noise, not a chest recording)",
     "validated": True},
    {"id": "breathing_recount", "group": "breathing",
     "text": "The recording suggests a different breathing rate. Count again for a full minute with the child calm.",
     "text_sw": "Rekodi inaonyesha kasi tofauti ya kupumua. Hesabu tena kwa dakika nzima mtoto akiwa ametulia.",
     "variants": {"count_needed": {
         "text": "The recording suggests fast breathing. Count the breaths for a full minute with the child calm: "
                 "IMCI needs your count.",
         "text_sw": "Rekodi inaonyesha kupumua haraka. Hesabu pumzi kwa dakika nzima mtoto akiwa ametulia: IMCI "
                    "inahitaji hesabu yako."}},
     "why": "IMCI: fast breathing is 50/min or more at 2 to 11 months and 40/min or more at 12 to 59 months; "
            "your count is the one IMCI uses.",
     "why_sw": "IMCI: kupumua haraka ni pumzi 50 au zaidi kwa dakika kwa miezi 2 hadi 11, na 40 au zaidi kwa miezi 12 hadi 59; "
               "hesabu yako ndiyo IMCI inatumia.",
     "source": f"{IMCI_2014}; {BPP_2022} p. 46",
     "validated": True},
    {"id": "cough_14_days", "group": "cough",
     "text": "Cough for {days} days or more: IMCI says refer for possible TB or asthma assessment. Ask about contact "
             "with anyone with TB.",
     "text_sw": "Kikohozi cha siku {days} au zaidi: IMCI inasema mpe rufaa achunguzwe TB au pumu. Uliza kama ameishi "
                "na mtu mwenye TB.",
     "why": "IMCI: cough for more than 14 days or recurrent wheeze, refer for possible TB or asthma assessment.",
     "why_sw": "IMCI: kikohozi cha zaidi ya siku 14 au mluzi unaojirudia, mpe rufaa achunguzwe TB au pumu.",
     "source": f"{IMCI_2014}; WHO TB operational handbook, Module 5, 2022; {BPP_2022} p. 49",
     "validated": True},
    {"id": "crackles_listen_again", "group": "lung",
     "text": "Crackles may be heard. Ask the child to cough or change position, then listen or record this spot "
             "again.",
     "text_sw": "Huenda kuna sauti za mkwaruzo. Mwambie mtoto akohoe au abadili mkao, kisha sikiliza au rekodi "
                "sehemu hii tena.",
     "why": "On held-out children, crackles heard again on a second recording were real 77% of the time, against "
            "40% when they cleared.",
     "why_sw": "Kwa watoto waliopimwa, sauti za mkwaruzo zilizosikika tena kwenye rekodi ya pili zilikuwa za kweli mara 77 kati ya "
               "100, na mara 40 kati ya 100 zilipotoweka.",
     "source": "SautiYaAfya held-out SPRSound children (prompt research doc)",
     "validated": True},
    {"id": "wheeze_ask_before", "group": "lung",
     "text": "Wheeze may be heard. Ask whether the child has wheezed before. IMCI says refer recurrent wheeze for "
             "assessment.",
     "text_sw": "Huenda kuna sauti ya mluzi. Uliza kama mtoto amewahi kutoa mluzi kabla. IMCI inasema mluzi "
                "unaojirudia upelekwe kwa uchunguzi.",
     "why": "IMCI: refer recurrent wheeze for assessment.",
     "why_sw": "IMCI: mpe rufaa mtoto mwenye mluzi unaojirudia achunguzwe.",
     "source": f"{IMCI_2014}; {BPP_2022}",
     "validated": True},
    {"id": "cough_how_long", "group": "cough",
     "text": "How many days has the child been coughing?",
     "text_sw": "Mtoto amekohoa kwa siku ngapi?",
     "why": "IMCI asks how long a cough has lasted; a cough of 14 days or more needs a TB or asthma assessment.",
     "why_sw": "IMCI inauliza kikohozi kimedumu muda gani; kikohozi cha siku 14 au zaidi kinahitaji uchunguzi wa TB au pumu.",
     "source": f"{IMCI_2014}; {BPP_2022} p. 49",
     "validated": True},
    {"id": "record_cough_again", "group": "recording",
     "text": "Fewer than 3 coughs were heard. Record again while the child coughs, phone held in the air.",
     "text_sw": "Chini ya vikohozi 3 vimesikika. Rekodi tena mtoto akikohoa, simu ikiwa hewani.",
     "why": "The cough checks need at least 3 coughs.",
     "why_sw": "Ukaguzi wa kikohozi unahitaji angalau vikohozi 3.",
     "source": "SautiYaAfya cough detector (benchmarks/cough_v1.json)",
     "validated": False,
     "validation_note": "Cough detector not yet tested on phone recordings of Kenyan children."},
    {"id": "coughing_fits", "group": "cough",
     "text": "Ask about coughing fits, a whoop, vomiting after coughing, pauses in breathing, and vaccine doses.",
     "text_sw": "Uliza kuhusu kikohozi cha mfululizo, sauti ya kuvuta, kutapika baada ya kukohoa, kusimama kupumua, "
                "na dozi za chanjo.",
     "why": "WHO pertussis case definition: cough of 2 weeks or more with fits, whoop or vomiting after coughing.",
     "why_sw": "Ufafanuzi wa WHO wa kifaduro: kikohozi cha wiki 2 au zaidi chenye mfululizo, sauti ya kuvuta au kutapika baada ya kukohoa.",
     "source": "WHO pertussis surveillance standard",
     "validated": False,
     "validation_note": "No whooping-cough recordings of children to test it on; off by default."},
]
IDS = [p["id"] for p in CATALOGUE]
PRIORITY = {pid: i + 1 for i, pid in enumerate(IDS)}
_BY_ID = {p["id"]: p for p in CATALOGUE}


def load_config(path=CONFIG_PATH, env=None):
    """Settings from prompts_config.json plus environment overrides. Unknown ids are ignored."""
    env = os.environ if env is None else env
    with open(path) as f:
        cfg = json.load(f)
    enabled = {pid: bool(cfg.get("enabled", {}).get(pid, pid != "coughing_fits")) for pid in IDS}
    for pid in (s.strip() for s in env.get("PROMPTS_OFF", "").split(",")):
        if pid in enabled:
            enabled[pid] = False
    days = cfg.get("cough_days_threshold", 14)
    if env.get("PROMPTS_COUGH_DAYS", "").strip():
        try:
            days = int(env["PROMPTS_COUGH_DAYS"])
        except ValueError:
            pass
    if days not in ALLOWED_COUGH_DAYS:
        days = 14
    return {"version": cfg.get("version", "prompts-1"), "max_shown": int(cfg.get("max_shown", 3)),
            "cough_days_threshold": days, "enabled": enabled}


def make(pid, cfg, variant=None, **extra):
    """One prompt object in the response schema."""
    p = _BY_ID[pid]
    text, text_sw = p["text"], p["text_sw"]
    if variant:
        text, text_sw = p["variants"][variant]["text"], p["variants"][variant]["text_sw"]
    days = cfg["cough_days_threshold"]
    out = {"id": pid, "priority": PRIORITY[pid], "group": p["group"],
           "text": text.format(days=days), "text_sw": text_sw.format(days=days), "text_sw_status": "draft",
           "why": p["why"], "why_sw": p["why_sw"], "source": p["source"], "validated": p["validated"],
           "changes_classification": False, "version": cfg["version"]}
    if p.get("validation_note"):
        out["validation_note"] = p["validation_note"]
    if variant:
        out["variant"] = variant
    out.update(extra)
    return out


def build(*, stridor_heard=False, unusable_spots=(), audio_breathing=None, crackles=False, wheeze=False,
          cough_reported=False, cough_days=None, cough=None, cfg=None):
    """Prompts for one child visit.

    unusable_spots: chest spot numbers that could not be analysed. audio_breathing: the audio_breathing block.
    cough_reported: the symptoms mention a cough. cough_days: days of cough entered by the health worker (or None).
    cough: analyze_cough(...) result (None when no cough recording was sent).
    Returns {"shown": [...], "not_shown": [...], "followups": {...}}; shown is at most max_shown long, in priority
    order. Nothing here reads or changes the classification."""
    cfg = cfg or load_config()
    on = cfg["enabled"]
    fired = []
    if stridor_heard and on["stridor_listen"]:
        fired.append(make("stridor_listen", cfg))
    if unusable_spots and on["record_again_chest"]:
        fired.append(make("record_again_chest", cfg, spots=sorted(unusable_spots)))
    ab = audio_breathing or {}
    if ab.get("recount_advised") and on["breathing_recount"]:
        variant = "count_needed" if ab.get("agrees_with_count") is None else None
        fired.append(make("breathing_recount", cfg, variant=variant))
    long_cough = cough_days is not None and cough_days >= cfg["cough_days_threshold"]
    if long_cough and on["cough_14_days"]:
        fired.append(make("cough_14_days", cfg, cough_days=cough_days))
    if crackles and on["crackles_listen_again"]:
        fired.append(make("crackles_listen_again", cfg))
    if wheeze and on["wheeze_ask_before"]:
        fired.append(make("wheeze_ask_before", cfg))
    usable_cough = cough is not None and cough.get("usable")
    coughing = cough_reported or (usable_cough and cough.get("coughs_detected", 0) > 0)
    if coughing and cough_days is None and on["cough_how_long"]:
        fired.append(make("cough_how_long", cfg, answer="days"))
    if cough is not None and (not usable_cough or not cough.get("enough_coughs")) and on["record_cough_again"]:
        fired.append(make("record_cough_again", cfg, **({} if usable_cough else {"detail": cough.get("message"), "problem": cough.get("problem")})))
    if usable_cough and cough.get("coughing_fits") and on["coughing_fits"]:
        fired.append(make("coughing_fits", cfg))

    fired.sort(key=lambda p: p["priority"])
    shown, not_shown = fired[:cfg["max_shown"]], fired[cfg["max_shown"]:]
    followups = {}
    # Answering "how many days" on the result screen: the app shows this prompt when the answer reaches the cut-off.
    if any(p["id"] == "cough_how_long" for p in shown) and on["cough_14_days"]:
        followups["cough_how_long"] = make("cough_14_days", cfg, when_days_at_least=cfg["cough_days_threshold"])
    return {"shown": shown, "not_shown": not_shown, "followups": followups}
