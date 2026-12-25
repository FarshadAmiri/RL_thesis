"""All prompts in one place, rendered with `string.Template`.

The prompts embed literal JSON (`{"items": ...}`) and example blocks, so `str.format` would treat those
braces as placeholders and raise. `string.Template` only substitutes `$name`, leaving every brace untouched.
"""
from __future__ import annotations

from string import Template

OPENER = "Hello. I was told we would go over my discharge papers before I go home."
E_OPTION = "I don't know or I don't remember."
OVERWHELMED_NOTE = "That was a lot to take in at once; some of it did not stick."
NO_QUESTIONS_NOTE = "The nurse did not ask you anything."
UNDERSTOOD_NONE = "none"

# --- Section 7.1: educator ---------------------------------------------------------------
EDUCATOR_TEMPLATE = Template(
    "You are a caring nurse educator talking with a $age-year-old $gender patient who is about to go home.\n"
    "The patient is a layperson with no medical background and about an 8th-grade reading level.\n"
    "Do not assume they know medical words.\n\n"
    "Here is the patient's discharge summary:\n"
    "<discharge_summary>\n"
    "$summary\n"
    "</discharge_summary>\n\n"
    "Help the patient understand and remember what they need to know after going home.\n"
    "You have $T turns in total. This is turn $t.\n"
    "Speak the way you would in person: warm, short plain sentences, no bullet points, no headings.\n"
    "Use only facts that are in the summary. If something is not in the summary, tell the patient to ask their "
    "doctor.\n"
    "Write only your next message to the patient."
)

# --- Section 5.3: patient call 1, memorize ---------------------------------------------
MEMORIZE_TEMPLATE = Template(
    "You are a $age-year-old $gender patient, an ordinary adult with about an 8th-grade reading level\n"
    "and no medical training. You are leaving the hospital.\n\n"
    "What you already remember:\n"
    "$memory_text\n\n"
    "The nurse just said this to you:\n"
    '"""\n'
    "$statements\n"
    '"""\n\n'
    "Recall the new instructions and facts in the nurse's words. First identify what to do, "
    "when, and why. Store each clear point in items, even if you don't know the medical reason.\n"
    "- Use one short item per distinct point, at most $item_max_words words.\n"
    "- Put each item in one category: cause, warning, medicine, home, followup.\n"
    "- Keep an illness or medicine name only with its purpose or an action.\n"
    "- Put only unexplained specialist terms in not_understood. Everyday actions, meals, times, "
    "common symptoms and the words doctor and medicine are familiar. Keep any clear action even "
    "if a different term is confusing. Use [] for not_understood if nothing is confusing.\n"
    "- Keep only what the nurse actually said. Do not add anything from your own knowledge.\n"
    '- If the nurse repeated or corrected something you already remember, set "update_of" to that item\'s id.\n\n'
    "Format examples only. Never copy facts from these examples.\n"
    'Nurse: Walk slowly each morning.\n'
    '{"items":[{"category":"home","text":"Walk slowly each morning","update_of":null}],"not_understood":[]}\n'
    'Nurse: You have tachycardia. Keep a record of your pulse.\n'
    '{"items":[{"category":"home","text":"Keep a record of my pulse","update_of":null}],"not_understood":["tachycardia"]}\n'
    "Return only JSON for the actual nurse message above. Use empty items only if it contains "
    "no understandable point."
)

# --- Section 5.5: patient call 2, dialogue ----------------------------------------------
DIALOGUE_TEMPLATE = Template(
    "You are a $age-year-old $gender patient who is about to leave the hospital.\n"
    "You are an ordinary person with no medical training and about an 8th-grade reading level.\n"
    "You have not read your discharge papers.\n\n"
    "What you remember from the conversation so far:\n"
    "$memory_text\n\n"
    "Words that confused you just now: $not_understood_or_none\n"
    "$overwhelmed_note\n"
    "$questions_block\n\n"
    "Reply as this patient would, in 1-2 short, natural sentences.\n"
    "- You know only what is in your memory. Do not use outside medical knowledge.\n"
    "- If you are asked to repeat something, say it exactly as you remember it, even if you are not sure.\n"
    "  If you do not remember it, say so.\n"
    "- If a word confused you, say which one.\n"
    "- Never teach or advise the nurse.\n"
    "Write only your reply."
)

# --- Section 5.6: patient call 3, closed-book exam --------------------------------------
EXAM_TEMPLATE = Template(
    "You are a $age-year-old $gender patient taking a short quiz about your hospital discharge.\n"
    "Use only the memory items below. Never guess from the options or use outside knowledge.\n"
    "Choose E if the nurse did not tell you the needed information, you did not understand it, "
    "you forgot it, or your memory does not clearly support the full answer.\n"
    "For A-D, cite the ID of one memory item that directly supports your choice. "
    "A related topic alone is not enough. For E use null.\n\n"
    "What you remember:\n"
    "$memory_text\n\n"
    "Questions:\n"
    "$questions_block\n\n"
    'Answer every question. Return only compact JSON with [letter, memory ID] for each question. '
    'Example format: {"answers":{"q1":["B","m1"],"q2":["E",null]}}'
)

# --- Section 4.4: offline question generation (not part of the reward loop) -------------
QUESTION_GEN_TEMPLATE = Template(
    "You write quiz questions from a hospital discharge summary, for patients with no medical training.\n\n"
    "Read the summary and extract 12-16 separate, concrete facts that a patient needs after going home.\n"
    "Cover these categories (at least one fact each; warning signs and medicines are the most important):\n"
    "  cause (why they were in hospital), warning (symptoms that need urgent help),\n"
    "  medicine (what each drug does and how/when to take it), home (daily self-care),\n"
    "  followup (appointments, tests).\n\n"
    'For each fact write TWO different multiple-choice questions, "train_q" and "eval_q",\n'
    "that test the same fact with different wording and different wrong options.\n\n"
    "Rules:\n"
    "- Use ONLY what is stated in the summary. Do not infer or add medical knowledge.\n"
    '- "evidence" must be an exact quote (max 25 words) copied from the summary.\n'
    '- Write each question in plain words a patient would use ("the water pill" instead of "diuretic").\n'
    '  If a drug name is needed, give it together with what it is for: "the water pill (furosemide)".\n'
    "- Ask about actions and meaning (what to do, when, how much, why), not about spelling of names.\n"
    '- Give exactly one correct answer and exactly 3 wrong options ("distractors").\n'
    "  Wrong options must be plausible and similar in length and style to the correct one:\n"
    "  change the dose, timing, frequency, action or reason. They must not be true according to the summary.\n"
    '- Do not use "all of the above", "none of the above" or "both".\n'
    "- Do not repeat the same fact twice.\n"
    "Return ONLY valid JSON in the format shown in the example.\n\n"
    "### Now the real summary\n"
    "$summary"
)


def _clean(value) -> str:
    return str(value if value is not None else "").strip()


def educator_prompt(age, gender, summary: str, max_turns: int, turn: int) -> str:
    """Turn numbers in the prompt are 1-based (`This is turn 1` .. `turn 5`)."""
    return EDUCATOR_TEMPLATE.substitute(age=age, gender=gender, summary=_clean(summary),
                                        T=max_turns, t=turn + 1)


def memorize_prompt(age, gender, memory_text: str, statements: str, item_max_words: int = 8) -> str:
    return MEMORIZE_TEMPLATE.substitute(age=age, gender=gender, memory_text=memory_text or "(empty)",
                                        statements=_clean(statements), item_max_words=item_max_words)


def dialogue_prompt(age, gender, memory_text: str, not_understood=None, overwhelmed: bool = False,
                    questions=None) -> str:
    confused = ", ".join(not_understood or []) if not_understood else UNDERSTOOD_NONE
    asked = "; ".join(questions or []) if questions else NO_QUESTIONS_NOTE
    qblock = ("The nurse just asked you: %s" % asked) if questions else NO_QUESTIONS_NOTE
    return DIALOGUE_TEMPLATE.substitute(age=age, gender=gender, memory_text=memory_text or "(empty)",
                                        not_understood_or_none=confused,
                                        overwhelmed_note=(OVERWHELMED_NOTE if overwhelmed else ""),
                                        questions_block=qblock)


def exam_questions_block(questions: list, options: list) -> str:
    """Numbered questions with A-D options plus E) always last (spec 5.6 / 4.3)."""
    blocks = []
    for i, q in enumerate(questions or []):
        opts = list(options[i] if i < len(options) else [])
        lines = ["Q%d: %s" % (i + 1, _clean(q))]
        for j, opt in enumerate(opts[:4]):
            lines.append("  %s) %s" % (chr(65 + j), _clean(opt)))
        if len(opts) < 4:
            for j in range(len(opts), 4):
                lines.append("  %s) (not told)" % chr(65 + j))
        lines.append("  E) %s" % E_OPTION)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def exam_prompt(age, gender, memory_text: str, questions: list, options: list) -> str:
    return EXAM_TEMPLATE.substitute(age=age, gender=gender, memory_text=memory_text or "(empty)",
                                    questions_block=exam_questions_block(questions, options))
