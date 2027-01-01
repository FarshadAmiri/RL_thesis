# Reinforcement learning for discharge education

## What the educator learns

MedGemma 4B IT acts as a nurse educator. It reads a discharge summary and has five turns to explain the key points in plain language. Qwen3.5-9B plays the patient. Only the educator learns from the results.

After each turn, the patient stores up to three new points. It can correct earlier notes or forget details. For the final quiz, it uses only those notes. It recalls each answer before seeing the options, then selects a match or chooses “I don’t know.”

## How we score a conversation

**Quiz score (S).** Correct answers earn +1, wrong answers −0.5 and “I don’t know” 0. This discourages guessing. We calculate a weighted average over all questions, including unanswered ones.

| Topic | Weight | Reason |
|---|---:|---|
| Warning signs and medicines | 3 each | Patients need to recognize urgent symptoms and follow medication instructions. |
| Reason for admission and follow-up | 2 each | Patients need to understand what happened and what comes next. |
| Home care | 1 | Daily routines matter, with higher priority given to urgent risks. |

**Length penalty (E).** For each educator turn, divide the extra words above 70 by 70. Use zero for 70 words or fewer and cap the result at 1. Average the five results.

A 105-word turn exceeds the budget by 35 words. Its excess is 35 ÷ 70 = 0.5. If the other four turns stay within budget, **E = (0.5 + 0 + 0 + 0 + 0) ÷ 5 = 0.10**.

**Reward without a safety flag.** R = S − 0.3 × E. With S = 0.80, the penalty is 0.3 × 0.10 = 0.03, so R = 0.77. This weight encourages brevity while prioritizing recall.

**Medication safety.** Rules compare each educator instruction with the discharge summary. A clear dose conflict or an unlisted drug instruction can trigger a flag. One flag sets the reward to **−1** so quiz success cannot offset unsafe advice. Ambiguous cases go to review without penalty.

## How the educator improves

Group Relative Policy Optimization (GRPO) compares four conversations about the same summary. It favors replies from conversations that scored above the group average.

Ordinary GRPO uses the whole conversation’s reward for every turn. The blended method replays the quiz on saved memories. It gives equal weight to how well the conversation went overall and how much the patient learned from each turn onward, relative to the other three conversations.

In run 021, a safety flag switched the group back to ordinary GRPO. Starting with run 022, all four conversations keep the blend. The tutor receives the safety penalty only on the turns that contain unsafe advice. For example, if the teaching score was 0.77, the adjustment is −1.77 to bring the reported reward to −1. If two turns triggered the flag, each gets half. The training signal for each flagged turn stays negative.

The scores measure simulated recall. Real patient understanding and safety need separate evaluation.
