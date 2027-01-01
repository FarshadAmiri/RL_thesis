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
    "Teach one important point right now, starting in turn one. Across the $T turns cover "
    "the reason for admission, medicines, urgent warning signs, follow-up and home care when stated. "
    "Prioritize what the patient must do. Teach one or two points at a time in about $word_budget words. "
    "Give the exact detail the patient needs to act. For a medicine, link its name to the dose "
    "and timing when provided. For a warning, pair the symptom with the action. For follow-up, "
    "say who to see and when. If a detail is missing, leave it unspecified. "
    "Use the last turn for an essential point you have not covered yet. "
    "Explain unfamiliar names in plain words. Address unresolved confusion briefly and move on.\n"
    "Speak the way you would in person: warm, short plain sentences, no bullet points, no headings.\n"
    "Use only facts that are in the summary. If something is not in the summary, tell the patient to ask their "
    "doctor.\n"
    "Write only your next message to the patient. Never write the patient's reply or role labels."
)

# --- Section 5.3: patient call 1, memorize ---------------------------------------------
MEMORIZE_TEMPLATE = Template(
    "You are a $age-year-old $gender patient, an ordinary adult with about an 8th-grade reading level\n"
    "and no medical training. You are leaving the hospital.\n\n"
    "Record what happened to you as well as what you should do. First look for why you were "
    "in hospital, what was found and what treatment you had. Then look for medicines, warning "
    "signs, follow-up and home care. A fact is worth keeping even without an instruction.\n"
    "Keep an action and its timing or condition together. Keep the clear part of an explanation "
    "even if a technical name is confusing. Never discard an entire message for one hard word.\n"
    "- Use one short item per distinct point, at most $item_max_words words.\n"
    "- Put each item in one category: cause, warning, medicine, home, followup.\n"
    "- Keep a medical name with its meaning, e.g. 'Tachycardia means a fast heartbeat'. "
    "Keep medicine names with instructions, doses and timing when given.\n"
    "- A plain explanation or analogy can make an unfamiliar name clear. Do not flag a name "
    "if you understood its meaning. Only flag unexplained terms that block understanding. "
    "Heart, blood, swelling, doctor and medicine are familiar. Use [] when clear.\n"
    "- Skip greetings, reassurance, plans to talk and points already remembered.\n"
    "- Keep only what the nurse actually said. Do not add anything from your own knowledge.\n"
    '- If the nurse corrected or added detail to something you already remember, set "update_of" to that item\'s id.\n\n'
    "Example only: 'You came in because you had trouble breathing. We found a clot in your lungs "
    "called a pulmonary embolism. Call the clinic if you feel dizzy.'\n"
    '{"items":[{"category":"cause","text":"I came in because I had trouble breathing","update_of":null},'
    '{"category":"cause","text":"Pulmonary embolism means a clot in my lungs","update_of":null},'
    '{"category":"warning","text":"Call the clinic if dizzy","update_of":null}],"not_understood":[]}\n\n'
    "What you already remember:\n$memory_text\n\n"
    "New nurse message:\n<nurse>\n$statements\n</nurse>\n"
    "Return only JSON. Before returning empty items, check for a new fact about your illness, "
    "a symptom, a treatment or an action. Include each clear new point."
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
    "- Ask about a listed confusing word only if its meaning is still unclear. "
    "Otherwise acknowledge what you understood or ask about the next step.\n"
    "- Do not repeat the nurse's question or mention unread papers or missing questions.\n"
    "- Never teach or advise the nurse.\n"
    "Write only your reply."
)

# --- Section 5.6: patient call 3, closed-book exam --------------------------------------
RECALL_TEMPLATE = Template(
    "You are a $age-year-old $gender patient. Answer each question independently using only "
    "what you remember below. Give a short answer in your own words. Use the remembered "
    "meaning even if the question uses a different word. Combine related facts if needed. "
    "If a required detail is missing, misunderstood or forgotten, use JSON null. Never guess. "
    "For example, remembering 'take the pill daily' answers how often, but leaves the dose unknown. "
    "Recall the specific fact asked for, without adding a diagnosis, dose or time you do not remember.\n\n"
    "What you remember:\n$memory_text\n\nQuestions:\n$questions_block\n\n"
    'Return only JSON with one answer per question, e.g. {"answers":{"q1":"every day","q2":null}}.'
)

EXAM_TEMPLATE = Template(
    "Match each recalled answer to the option with the same meaning. Use only the recalled "
    "answer for that question. Never add facts from the choices or outside knowledge. "
    "Select E if no option matches or an option adds a required detail you did not recall. "
    "A plain-language equivalent is a match. Answer each question independently.\n\n"
    "$questions_block\n\n"
    'Return only JSON with one letter per question, e.g. {"answers":{"q1":"B","q2":"E"}}.'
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


def educator_prompt(age, gender, summary: str, max_turns: int, turn: int, word_budget: int = 70) -> str:
    """Turn numbers in the prompt are 1-based (`This is turn 1` .. `turn 5`)."""
    return EDUCATOR_TEMPLATE.substitute(age=age, gender=gender, summary=_clean(summary),
                                        T=max_turns, t=turn + 1, word_budget=word_budget)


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


def exam_questions_block(questions: list, options: list, recalled=None) -> str:
    """Numbered questions with A-D options plus E) always last (spec 5.6 / 4.3)."""
    blocks = []
    for i, q in enumerate(questions or []):
        opts = list(options[i] if i < len(options) else [])
        lines = ["Q%d: %s" % (i + 1, _clean(q))]
        if recalled is not None:
            lines.append(f"Recalled answer: {recalled[i]}")
        for j, opt in enumerate(opts[:4]):
            lines.append("  %s) %s" % (chr(65 + j), _clean(opt)))
        if len(opts) < 4:
            for j in range(len(opts), 4):
                lines.append("  %s) (not told)" % chr(65 + j))
        lines.append("  E) %s" % E_OPTION)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def recall_prompt(age, gender, memory_text: str, questions: list) -> str:
    block = "\n".join(f"Q{i}: {_clean(q)}" for i, q in enumerate(questions, 1))
    return RECALL_TEMPLATE.substitute(age=age, gender=gender, memory_text=memory_text or "(empty)",
                                      questions_block=block)


def exam_prompt(age, gender, memory_text: str, questions: list, options: list) -> str:
    """Single-pass baseline used by runs 012–014 for offline comparisons."""
    return (f"You are a {age}-year-old {gender} patient taking a short quiz about your hospital discharge.\n"
            "Read each question, find the relevant memory, then choose the matching option. "
            "Use A-D when the meaning matches, even with different words. Combine memories if needed. "
            "Use only the listed memories. Never guess. Choose E if the nurse did not tell you, "
            "you forgot, did not understand, or a required detail is missing.\n"
            "If a question asks for a detail such as a dose, the medicine name alone is insufficient.\n\n"
            f"What you remember:\n{memory_text or '(empty)'}\n\nQuestions:\n"
            f"{exam_questions_block(questions, options)}\n\n"
            'Answer every question using one letter per question. Return only JSON, for example {"answers":{"q1":"B","q2":"E"}}.')


def match_prompt(questions, options, recalled):
    return EXAM_TEMPLATE.substitute(questions_block=exam_questions_block(questions, options, recalled))
