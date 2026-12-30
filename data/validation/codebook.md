# How the paragraphs were labelled

I tested the word lists against labelled paragraphs. Each paragraph was labelled yes (1) or no (0) on the questions below, using only its own text. The definitions were fixed before the word lists existed.

- **AI labels:** 340 paragraphs, labelled by AI on all eight questions. 100 were used to adjust the word lists and 240 to score them.
- **My labels:** I labelled 50 of those 240 for **attack**, without seeing the AI's labels. My labels matched on all 50 (`outputs/human_check.txt`).

## Definitions
| Label | Counted as yes if the paragraph… | Not enough on its own |
|---|---|---|
| **quebec** | refers to Quebec as a place, people, society or government ("Quebeckers", "la nation québécoise") | the party name "Bloc Québécois"; a riding name; a Quebec city or town alone |
| **canadians** | refers to Canadians as people: "Canadians", "Canadian families", "les Canadiens et les Canadiennes" | "Canada" the country; "Government of Canada"; names of institutions |
| **provinces** | refers to provinces or territories as governments, or to who has jurisdiction | naming one province as a place |
| **attack** | criticises a party, a leader, an MP or a government (present or past, federal) | criticising a situation without blaming any of them; neutral disagreement |
| **dollars** | gives an amount of money | "millions of people"; "funding" without an amount |
| **spending** | says a government has spent, is spending or will or should spend, fund or invest | tax cuts; private spending; costs with no government spending |
| **negative** | is mainly negative or critical in tone | a mention of a problem inside a mainly positive or neutral paragraph |
| **number** | gives a specific quantity: an amount, a percentage or a count written in figures or words | dates, years, ages of laws, bill, clause and section numbers, "one of the" |

## Borderline cases
- **number:** time spans in years ("the past four years") and legal ages don't count. A waiting time in days does.
- **attack:** agencies such as the Canada Revenue Agency don't count as a government. For my 50 labels, I also counted clearly implied criticism, such as a pointed question. The definition used for the AI labels didn't say either way.
