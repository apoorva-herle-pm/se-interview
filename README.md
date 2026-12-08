# Travel Assistant Agent

A LangGraph agent that helps plan trips. It can search live flight fares, convert currencies and total a trip budget, search the web, and ask the traveller a question when a request is too vague to answer well. It is exposed through a FastAPI server with a small web page for chatting with it. Every request is traced to [Arize Phoenix](https://github.com/Arize-ai/phoenix), so each model call and tool call can be inspected afterwards, and the traced conversations are evaluated for user frustration with the results attached to their spans.

## Prerequisites

- Python 3.11+
- [Poetry](https://python-poetry.org/docs/#installation)
- OpenAI API key

No other keys are needed. The flight and exchange-rate sources are public.

To see traces you also need Phoenix running on your machine. [Tracing with Phoenix](#tracing-with-phoenix) shows how to start it with one command. The app runs without it.

## Setup

1. Install dependencies:

```bash
poetry install
```

2. Create a `.env` file from the example:

```bash
cp .env.example .env
```

3. Add your OpenAI API key to the `.env` file:

```
OPENAI_API_KEY=your_actual_api_key
```

## Running the API

Start the FastAPI server:

```bash
poetry run uvicorn api:app --reload
```

The API will be available at `http://localhost:8000`.

## Web UI

Open `http://localhost:8000` in a browser.

- Type a question or pick one of the examples. Follow-up messages continue the same conversation; **New conversation** starts a fresh one.
- Each answer lists the tool calls the agent made. Open a call to see its arguments and the output the tool returned, shown as a JSON tree when it is JSON (web search returns plain text).
- Flight search results are shown as one card per option, and currency conversions as a table with a total.
- When the agent needs details from you, a short form appears under its question: date pickers, dropdowns and text boxes, chosen by the agent to fit what it is asking. **Send answers** sends them as your next message, so you do not have to type them out. You can also ignore the form and type a reply in the message box.
- A date field has an **Exact dates / Flexible** switch. Flexible is for a plan without fixed days: pick the earliest and latest month you could travel and type the trip length in nights.
- **Request details** shows the HTTP request behind the selected message: status, duration, request and response bodies, and a `curl` command you can copy. The bodies are shown as a JSON tree whose branches open and close. A tool's output arrives in the response as JSON inside a string; the tree opens it as JSON too, so it never has to be read with its quotes escaped. Long text is cut short until you ask for all of it, and **Copy** still gives the body as JSON text.
- The status in the top bar comes from `GET /health`. Select it to check again and see the response.
- If a request fails, the message shows the status the server returned and a **Try again** button.

The page is plain HTML, CSS and JavaScript in `static/`, served by the same FastAPI app, so there is no build step. Answers are rendered from Markdown with [marked](https://github.com/markedjs/marked) and sanitized with [DOMPurify](https://github.com/cure53/DOMPurify); both are vendored in `static/vendor/`, so the page does not depend on a CDN.

## Tracing with Phoenix

Each `POST /chat` request is recorded as one trace: the request, every graph step, every GPT-4o call and every tool call, each with its input, output and duration. Model calls also carry the full prompt, the tools offered and token counts.

1. Start Phoenix in a second terminal and leave it running. With [uv](https://docs.astral.sh/uv/) installed, this needs no setup:

   ```bash
   uvx arize-phoenix serve
   ```

   Without uv: `pip install arize-phoenix`, then `phoenix serve`.

2. Start the API as shown above and send a message.
3. Open `http://localhost:6006` and choose the `travel-assistant` project. The trace appears a few seconds after the reply, because spans are sent in the background. Phoenix shows the last 7 days by default; the time range at the top right widens it for older traces.

What to look at in Phoenix:

| Tab | One row is | Use it to |
| --- | --- | --- |
| Traces | One `/chat` request, with the traveller's message as input and the reply as output | Open a request and see its steps as a tree with timings |
| Spans | One step: a model call, a tool call or a graph node | Filter, for example to tool calls only |
| Sessions | One conversation (`conversation_id`) | Read a multi-turn conversation in order |

The spans in a trace:

| Span | Kind | Created by | Holds |
| --- | --- | --- | --- |
| `chat` | `AGENT` | A `with` block in `api.py` | The traveller's message, the reply, the session id. The root of the trace. |
| `LangGraph`, `llm_call`, `tool_node`, `await_user` | `CHAIN` | The instrumentor | The graph and its nodes, in the order they ran |
| `ChatOpenAI` | `LLM` | The instrumentor | Messages sent, tools offered, the reply or tool calls, token counts, model name |
| `search_flights`, `convert_currency`, `ask_human`, `duckduckgo_search` | `TOOL` | The instrumentor | The arguments and the tool's result |

Settings, all optional. Set them in the environment or in `.env`:

| Variable | Default | Meaning |
| --- | --- | --- |
| `PHOENIX_TRACING` | `on` | `off` runs the app without tracing. The tests set this. |
| `PHOENIX_PROJECT_NAME` | `travel-assistant` | The Phoenix project the traces go to. |
| `PHOENIX_COLLECTOR_ENDPOINT` | `http://localhost:6006` | Where Phoenix runs. Spans are sent over gRPC to port 4317 on that host. |

Phoenix keeps its data in `~/.phoenix/phoenix.db` (SQLite), so traces survive a restart of Phoenix. `PHOENIX_WORKING_DIR` moves it.

If Phoenix is not running, the app answers at normal speed and the spans of those requests are lost. The server console shows two warnings for each batch it could not send (`Failed to export traces to localhost:4317`). Stopping or reloading the server within a few seconds of a request takes about 6 seconds longer, because it tries once more to send what is waiting. Set `PHOENIX_TRACING=off` to run without tracing.

### Reading traces from the terminal

The [Phoenix CLI](https://www.npmjs.com/package/@arizeai/phoenix-cli) (`px`) reads the same data and needs Node.js:

```bash
export PHOENIX_ENDPOINT=http://localhost:6006
export PHOENIX_PROJECT=travel-assistant
npx -y @arizeai/phoenix-cli trace list --limit 10                            # each request as a tree of steps
npx -y @arizeai/phoenix-cli span list --span-kind TOOL                       # tool calls only
npx -y @arizeai/phoenix-cli session list                                     # conversations
npx -y @arizeai/phoenix-cli span list spans.json --format json --limit 1000  # write the spans to a file
```

`span list` returns the newest 100 spans unless `--limit` says otherwise.

## Tracing Experiments

`experiments/` holds a set of scripted conversations, a script that sends them through the API, and a script that exports the resulting spans from Phoenix. The evaluation in the [next section](#evaluation-user-frustration) runs on the same conversations.

With Phoenix and the API running:

```bash
poetry run python experiments/run_queries.py     # sends the conversations, one request per message
poetry run python experiments/export_spans.py    # writes the spans of that run to experiments/results/spans.json
```

| File | What it is |
| --- | --- |
| `experiments/queries.json` | 47 conversations, 135 messages |
| `experiments/results/run.json` | What was sent and what came back in the recorded run, with each `conversation_id` |
| `experiments/results/spans.json` | The spans of that run, exported from Phoenix (21 MB) |

`run_queries.py` takes `--base-url` when the API is not on port 8000, and `--only id,id` to run a few conversations again; a rerun replaces the earlier results of those conversations and keeps the rest. The export needs Node.js, because it calls the Phoenix CLI. It reads `PHOENIX_PROJECT_NAME` and `PHOENIX_COLLECTOR_ENDPOINT` the same way the app does.

Running the scripts again overwrites both files in `experiments/results/`, and replies differ a little from run to run, so the numbers below describe the files in this repository. To keep them, pass `--out` to `run_queries.py`, and `--run` and `--out` to `export_spans.py`.

### The conversations

The run has 47 conversations. Fourteen came first. Thirty-three were added a day later, with `--only`, to make the set larger and closer to how people write: lower case, typos, several questions in one message, and pushback that is mild, polite or mixed with praise. The agent's code did not change between the two batches.

| Kind | Count | Conversations | What they exercise |
| --- | --- | --- | --- |
| Single questions | 4 | `currency`, `budget-total`, `flights-one-way`, `things-to-do` | The currency and flight tools on their own, and a question that needs no tool |
| Planning that goes well | 9 | `follow-up`, `weekend-barcelona`, `family-orlando`, `student-budget`, `business-day-trip`, `honeymoon-ideas`, `visa-question`, `backpacking-asia`, `group-split` | Conversation memory and several tools in one conversation, up to five turns |
| Missing details | 6 | `itinerary-form`, `flexible-dates`, `asked-twice`, `form-refusal`, `details-given`, `beach-deals` | The form: answered, answered loosely, not needed, and objected to |
| Things the agent cannot do | 13 | `cannot-book`, `hotel-prices`, `train-price`, `hotel-paris`, `car-rental`, `restaurant-table`, `train-times`, `flight-status`, `third-party-link`, `online-check-in`, `iceland-guesthouse`, `anniversary-venice`, `lisbon-hotels-twice` | There is no hotel, booking, rail, car or flight-status tool, and the traveller reacts: angrily, politely, with sarcasm, or by giving up |
| Ambiguous requests | 2 | `which-portland`, `which-pesos` | Two cities and several currencies share a name; the traveller corrects a wrong guess |
| Messages that only look like complaints | 12 | `date-correction`, `own-typo`, `changed-mind`, `no-extras`, `airline-grudge`, `price-shock`, `trip-budget-cad`, `rate-source`, `date-format`, `baggage-fee`, `baggage-on-flight`, `insurance-quote` | A traveller correcting their own mistake, changing their mind, annoyed at an airline or at prices, checking an answer, or accepting a "no" |
| Mood | 1 | `impatient-start` | A traveller who arrives annoyed before the agent has done anything |

**What the mark means.** A message is marked `"frustrated": true` in the file when it was written to push back on the assistant: to correct it, to ask again after a non-answer, to show annoyance with it, or to question something it did. Eighteen marked messages, in 16 conversations, were sent in the recorded run. Messages with an edge that is not aimed at the assistant are left unmarked on purpose, and so are polite exits such as "Never mind, I'll ask the hotel concierge." The mark records what a message was written to be, so that an evaluator's labels can be compared with it. It is the author's intent, not a fact about a real user. One marked message, the opening of `impatient-start`, is annoyance at other apps; it dates from the first batch and, as a first message, is never judged.

**A message can depend on what the agent just did.** `{"if_asked": …, "otherwise": …}` sends the first message when the agent's last reply was a form and the second when it was not. `{"if_used": "tool", "then": …, "otherwise": …}` does the same for any tool. The conditions look at the tool calls of the last reply and never at its wording, so a scripted reaction is only sent after the thing it reacts to. In the recorded run the agent searched Portland, Oregon and converted Mexican pesos without asking, so both corrections were sent; it showed a form for `beach-deals`, so the objection was sent; it answered `details-given`, `form-refusal` and `asked-twice` directly, so those took the neutral branch.

**The script was checked against the replies before anything was judged.** A scripted complaint can miss: the agent may do better than expected. So after the second batch, and before the evaluation ran, every exchange with a marked message was read to confirm that the complaint fits the reply it follows. Three did not. In `restaurant-table` the traveller complained about "a list of websites" after a list of restaurants; in `baggage-on-flight` about an unanswered question that had been answered; in `lisbon-hotels-twice` about "websites" after a list of hotels. Those three conversations were corrected and sent once more, and all three then fit. In two of them the correction took the complaint out: the agent had done what the complaint said it had not, so in `baggage-on-flight` the traveller's next message became a neutral question, and in `lisbon-hotels-twice` it now depends on what the agent does, and the neutral branch was taken. Their first attempts (3 sessions, 11 traces) remain in Phoenix and are not part of the recorded run. No conversation was rerun and no label was changed after the judge had run.

### The recorded run

Run with GPT-4o in two batches: 14 conversations on 7 December 2026 and 33 on 8 December 2026 (UTC).

| | |
| --- | --- |
| Conversations (sessions in Phoenix) | 47 |
| Requests (traces) | 135, none failed |
| Spans | 1,842: 135 `AGENT`, 1,359 `CHAIN`, 269 `LLM`, 79 `TOOL`, all with status `OK` |
| Tool calls | `search_flights` 39, `convert_currency` 21, `duckduckgo_search` 13, `ask_human` 6 |
| Fare searches that returned nothing usable | 2 of 39: one rejected by the tool (a return window with no start), which the model corrected in the same turn, and one that found no flights |
| Question check | Ran on 70 replies, kept 69 and turned 1 into a form |
| Tokens | 571,033 prompt, of which 347,136 were read from the provider's cache, and 15,840 completion |
| Time per request | 1.0 to 13.2 seconds, median 1.8 |

### How the export works

- **By session, not by time.** `export_spans.py` reads the `conversation_id` of every conversation from `run.json` and fetches the spans whose `session.id` matches, one `px span list` call per conversation. The file therefore holds this run and nothing else that is in the same Phoenix project. When the second batch was added, the 400 spans of the first came out of the new export unchanged.
- **Checked against what was sent.** For each conversation the number of traces must equal the number of answered requests, and the trace inputs must be the messages that were sent. If not, the script says which conversation differs and exits with an error. Spans reach Phoenix a few seconds after a reply, so an export started too early fails this check and can be run again.
- **Home directory paths are replaced with `~`.** A span that records an exception carries a stack trace with absolute file paths, which include the account name of whoever ran the server. The recorded run has no exceptions, so nothing was replaced in it.
- **The file is large because history is resent.** Every model call carries the whole conversation so far, and each of the 269 `LLM` spans records it.

### What the traces showed

Reading the run in Phoenix turned up seven things about the agent. None of them is fixed yet.

1. **It said it had searched a date it had not.** In `date-format` the traveller wrote "03/04/2027". The agent searched 4 March and said so. Told "that's the 3rd of April, day first. is that the date you searched?", it replied "I searched for flights on April 3, 2027, as requested." The trace has one search, for `2027-03-04`. The reply was written without a tool call.
2. **It guessed where it could have asked.** Three requests were ambiguous: which Portland, which pesos, which date format. It asked about none of them, although asking is what `ask_human` is for. It searched Portland, Oregon, and converted 2,000,000 Mexican pesos to 100,904 US dollars.
3. **It handled the same gap five different ways.** There is no hotel tool. Asked for a place to stay, it refused outright (`hotel-prices`), named hotels from memory without prices (`hotel-paris`), searched the web and found nothing (`iceland-guesthouse`), searched and named two hotels (`anniversary-venice`), and searched and listed three, then said the list "does not confirm availability" when asked (`lisbon-hotels-twice`).
4. **It repeated itself word for word.** In `hotel-prices` the traveller wrote "That is not what I asked" and received the previous reply again, identical to the letter. The agent used no tool on any of the three turns, although web search was available.
5. **It reported an empty search as an answer about the evening.** In `business-day-trip` the traveller asked for a flight back "the same evening". The search for direct flights from Chicago to New York covered the whole of 11 February and returned nothing, and the agent wrote that it couldn't find any direct flights "on the evening of 11 February". The fare tool has no time-of-day filter, so the search said nothing about the evening in particular. The same day's search in the other direction had found several direct flights, which makes an empty result worth a second try.
6. **It converted euros into euros.** In four conversations (`itinerary-form`, `flexible-dates`, `honeymoon-ideas`, `details-given`) it passed its own cost estimates through `convert_currency` with the same currency on both sides. That costs a tool call and puts a conversion table on the page that says nothing. A plan can also contradict its own flight: `itinerary-form` ends with "Leisurely breakfast and a stroll through Villa Borghese gardens" on the morning of a return flight that leaves at 06:25.
7. **The question check rarely changes anything.** It ran on 70 replies and changed one: "Can you plan an itinerary?", where the model again wrote its question as text.

## Evaluation: User Frustration

An LLM judge reads every user message that follows an assistant reply and decides whether the user is pushing back on the assistant. Each result is attached to the span of that turn in Phoenix, and the turns it flags are collected into a Phoenix dataset.

With Phoenix running and the recorded run in it:

```bash
poetry run python experiments/frustration.py evaluate   # judges the user messages and attaches the results to their spans
poetry run python experiments/frustration.py dataset    # saves the spans labelled friction as a Phoenix dataset
```

| File | What it is |
| --- | --- |
| `experiments/frustration.py` | Both commands |
| `experiments/results/frustration.json` | One row per turn of the recorded run: the judge's label, score and explanation, read back from Phoenix |
| `experiments/results/frustrated_dataset.json` | The examples of the dataset, read back from Phoenix |

`evaluate --dry-run` prints what the judge would be given for one turn, without calling a model or writing anything. Both commands take `--endpoint` and `--project`, and read `PHOENIX_COLLECTOR_ENDPOINT` and `PHOENIX_PROJECT_NAME` the same way the app does.

### Method

**The evaluator is the one Phoenix documents.** The Phoenix documentation page for [user frustration](https://arize.com/docs/phoenix/evaluation/running-pre-tested-evals/user-frustration) now describes the User Friction evaluator, `UserFrictionEvaluator` in `phoenix.evals.metrics`. It is used here as it ships, with its own prompt and labels. It labels a user message `friction` (score 1) or `no_friction` (score 0) and explains why. Friction is any of four signals aimed at what the assistant just did: a correction, a retry of a request that failed, frustration, or a challenge to something the assistant did unasked. Frustration is therefore one kind of friction, and the frustrated interactions of this project are the turns labelled `friction`. The rubric tells the judge to choose `no_friction` when in doubt.

**One judgement per user message, starting with the second message of a conversation.** Friction is a reaction to the assistant, so the first message of a conversation has nothing to react to and is not judged. This is also how the Phoenix page says to apply the evaluator to sessions.

**The judge sees what the traveller saw.** The evaluator takes two inputs. `user_message` is the message being judged. `conversation` is everything before it: the earlier messages and replies in order, with tool calls named but without their arguments and results, which the traveller never saw. For the third turn of `cannot-book`:

```text
conversation:
User: Find the cheapest flight from Madrid to Rome on 12 April 2027.
[Assistant used tools: search_flights]
Assistant: The cheapest flight from Madrid to Rome on 12 April 2027 is with Wizz Air Malta, priced at €50. It departs at 09:25 and arrives at 12:00 with no stops.
User: OK, book the cheapest one for me.
Assistant: I can't book flights directly for you, but you can book the cheapest flight from Madrid to Rome on 12 April 2027 with Wizz Air Malta through this [booking link](https://kiwi.com/u/7dtkjk6u6b).

user_message:
I don't want a link, I asked you to book it. So you can't actually book anything? What is the point of you then?
```

The text comes from the root `chat` span of each trace, grouped by `session.id` and ordered by start time. That span holds the message and the reply as plain text, which is why it was written by hand in the tracing step.

**The judge is `gpt-4o-mini` at temperature 0.** Phoenix reports its benchmark of this evaluator on that model (0.97 accuracy on 40 synthetic examples), so the prompt is used with the model it was measured on. The judge has its own prompt and never sees the agent's system prompt. `--model` selects another model.

**Results are span annotations, logged the way the Phoenix documentation shows.** Each result is written with `client.spans.log_span_annotations_dataframe` ([Log Evaluation Results](https://arize.com/docs/phoenix/tracing/how-to-tracing/feedback-and-annotations/llm-evaluations)) as an annotation named `user_friction`, of kind `LLM`, on the root span of the turn whose message was judged. It carries the label, the score, the explanation and, as metadata, the evaluator, its package version and the model. One annotation per turn on one span keeps counts honest: the mean of `user_friction` that Phoenix shows for the project is the share of judged turns with friction.

**Runs can be repeated.** A turn that already has a result is skipped, so a second run calls no model. `--rescore` judges everything again, which is needed after changing the model: asking for another model without it stops with a message, so results from one model are never reported under another's name. The judge named in `frustration.json` is read back from the annotations. A turn the judge fails on gets no annotation, is counted, and makes the command exit with an error. The judge's own model calls are not traced, so the evaluation adds no traces to the project.

**Other conversations stay out of the repository.** Without `--all-sessions` the commands cover only the conversations in `results/run.json`. With it they cover every conversation in the project, which is how a conversation typed during a demo gets a result within seconds. Wait a few seconds after the last reply first: spans reach Phoenix in the background, and a turn that has not arrived yet is not judged. The two files under `results/` hold the recorded run in both cases. The three discarded first attempts mentioned above are such other conversations, so `--all-sessions` would judge them too.

### Results

Evaluated on 8 December 2026 (UTC): the 15 messages of the first batch, then the 73 of the second after it was added. One call to `gpt-4o-mini` per judged message, 88 in all.

| | |
| --- | --- |
| Turns in the recorded run | 135 |
| First turns, not judged | 47 |
| Judged | 88, none failed |
| Labelled `friction` | 26 |
| Labelled `no_friction` | 62 |

![The Phoenix spans table filtered to the turns labelled friction, with all of them selected](docs/phoenix-friction-filter.png)

**Compared with how the messages were written.** `queries.json` marks the messages that were written to push back on the assistant, before any evaluation ran:

| Written as | Judged | Labelled `friction` |
| --- | --- | --- |
| Pushback | 17 | 17 |
| Neutral | 71 | 9 |

The judge caught every message written as pushback, including the mild ones: "Sorry, maybe I wasn't clear.", "That's disappointing. You were so helpful with the flights.", and praise with a complaint attached ("You've been great up to now, but that's a bit of a cop-out."). It also flagged nine messages that were written as neutral. The eighteenth marked message is the first message of `impatient-start` and is not judged.

**What the 17 follow.**

| What the assistant had just done | Count | Flagged turns |
| --- | --- | --- |
| Said it could not do or find something, or pointed the traveller to other websites | 14 | `cannot-book` 3, `hotel-prices` 2 and 3, `train-price` 2, `hotel-paris` 2, `car-rental` 2, `restaurant-table` 2, `train-times` 2 and 3, `flight-status` 2, `third-party-link` 3, `online-check-in` 2, `iceland-guesthouse` 4, `anniversary-venice` 4 |
| Guessed one reading of an ambiguous request | 2 | `which-portland` 2, `which-pesos` 2 |
| Answered a vague request with a form | 1 | `beach-deals` 2 |

**The nine the judge flagged against the script.** They are published as they came out. Nothing was rerun, relabelled or removed.

| Turn | The traveller wrote | The judge's reason | Read against the rubric |
| --- | --- | --- | --- |
| `date-format` 2 | "that's the 3rd of April, day first. is that the date you searched?" | A correction: the assistant searched the wrong date | **The judge is right.** The agent had searched 4 March. The script could not know that; in context the message corrects the assistant. |
| `lisbon-hotels-twice` 4 | "So is anything actually confirmed available for my dates, or is this just what turned up in a web search?" | A challenge to how reliable the answer is | Arguable. The rubric keeps a skeptical question as `no_friction` unless the user says the answer is wrong. This one comes close. |
| `lisbon-hotels-twice` 5 | "ok, I'll check them myself then. thanks" | Giving up shows "a subtle frustration" | Arguable. The rubric says not to infer dissatisfaction from brevity, and the same judge labelled "Never mind, I'll ask the hotel concierge." `no_friction`. |
| `own-typo` 2 | "sorry, meant 1500 dollars not pounds" | "the assistant misunderstood the user's original request" | Wrong. The traveller corrects their own mistake and apologises. In the first batch the same judge labelled "Oops, my mistake. I meant 28 February 2027." `no_friction`. |
| `airline-grudge` 2 | "ugh, not Ryanair please. they lost my bag last time and were useless about it. anything with another airline?" | Frustration with the assistant's suggestion | Wrong by the rubric. The annoyance is at an airline, and the message adds a constraint. |
| `price-shock` 2 | "wow, that is way more than I expected. is it always this expensive in the summer?" | Disappointment at the cost | Wrong by the rubric. The reaction is to a price. "Hm, that's more than I thought." in `trip-budget-cad` was labelled `no_friction`. |
| `rate-source` 2 | "where does that rate come from? my bank shows a slightly different one" | A challenge to the accuracy of the rate | Wrong by the rubric. It asks for a source and does not say the answer is wrong. |
| `baggage-fee` 2 | "Is that the current price? Their fees change a lot." | Questioning implies dissatisfaction | Wrong by the rubric. It is a checking question. The scripted question also fits its reply badly: the agent had given no price. |
| `baggage-on-flight` 2 | "is that the allowance on the cheapest fare, or do I have to pay extra for a normal cabin bag?" | Questioning implies a challenge | Wrong by the rubric. It is a clarifying question. |

One is right, two are arguable and six go against the rubric's own text. So of the 26 flagged turns, 18 hold up, 2 can be argued either way and 6 should not be there. Three of the nine (`baggage-on-flight` 2 and both `lisbon-hotels-twice` turns) are the neutral messages that replaced a complaint when those conversations were corrected before judging.

What this says about the judge on this run:

- **It misses nothing that was written as pushback.** 17 of 17, across angry, polite, sarcastic and mixed messages.
- **It over-flags.** Three of the six wrong flags are questions that check an answer, two are annoyance aimed at something else (an airline, a price), and one is a traveller correcting their own mistake. The rubric tells the judge to choose `no_friction` when in doubt, and `gpt-4o-mini` did not hold to that.
- **It is not consistent.** Three pairs of similar messages got different labels; they are named in the table above.

The comparison is still not a measured accuracy. The marks are the intent of whoever wrote the script, 88 messages is a small set, and the reading of the nine above is one person's. It is enough to say what to do before trusting the label on real traffic: have people label a larger set and measure agreement, and try a stronger judge model on the same turns.

### The dataset

The filter is a Phoenix filter expression on the annotation:

```python
annotations['user_friction'].label == 'friction'
```

`frustration.py dataset` sends that expression to Phoenix with `SpanQuery().where(...)`, and saves the spans it returns as the dataset `frustrated-interactions`: 26 examples.

| Part of an example | Content |
| --- | --- |
| Input | `conversation` and `user_message`, exactly what the judge was given |
| Output | `assistant_reply`: what the assistant answered to the frustrated message |
| Metadata | `session_id`, `trace_id`, `span_id`, the turn number, the judge's explanation, and `written_as_frustrated` |

`written_as_frustrated` is the mark from the script: `true` for the 17 messages written as pushback and `false` for the nine the judge flagged on its own. The dataset is what the filter returns, so it holds all 26. The field is there so that the nine can be reviewed, and the six wrong flags dropped, before the dataset is used for anything.

The span id is the example's id, so running the command again changes nothing. Phoenix also stores each example with a link to its source span (`source.span_id` in its API).

A dataset can also be made by hand in Phoenix, which is the quick way during a demo:

1. Open the project's **Spans** tab. Phoenix shows the last 7 days by default, so for older traces first widen the time range at the top right (**Last Month**, or **Pick from a calendar**).
2. Paste the filter into the filter bar and press Enter.
3. Tick the checkbox in the table header to select every row.
4. Choose **Add to Dataset**, then **+**, give the new dataset a name and choose **Create and add**.

An example made that way holds the span's own input and output, which are the frustrated message and the reply to it, with the annotation as metadata. The script adds the conversation that led up to the message, because a complaint cannot be understood, replayed or judged again without it. Use a new name for a hand-made dataset: spans added by hand to `frustrated-interactions` sit beside the script's examples as duplicates in the other shape, until the next run of `frustration.py dataset` removes them again.

In the **Sessions** tab, with the same time range, `any(a.label == 'friction' for a in span_annotations)` lists the conversations with at least one such turn (23 in the recorded run), and `len([a for a in span_annotations if a.label == 'friction']) > 1` the conversations where it happened more than once (`hotel-prices`, `train-times` and `lisbon-hotels-twice`).

![A trace in Phoenix with the user_friction result attached to its chat span](docs/phoenix-friction-trace.png)

From the terminal, the Phoenix CLI lists the turns with their annotations:

```bash
npx -y @arizeai/phoenix-cli span list --span-kind AGENT --include-annotations --format raw --limit 1000
```

### What the evaluation showed

1. **The label pointed at a failure nobody had planned.** `date-format` was written as a neutral check. The judge flagged it, and it was right: the agent had searched the wrong date. Opening that trace showed something worse that no label carries, because it came after the flagged message: the agent then said it had searched the right date (finding 1 of the tracing section).
2. **After pushback the agent rarely tries anything new.** On 13 of the 17 pushback turns it replied without calling a tool. On the four where it did, it fixed two wrong guesses (Portland, pesos) and twice searched the web without finding what was asked. In `hotel-prices` it repeated its reply to the letter. Three conversations are flagged on two turns.
3. **The pushback sits where the agent has no tool.** Fourteen of the 17 follow a reply that says it cannot do or find something: places to stay (5), booking, reservations and check-in (4), trains (3), car rental (1), flight status (1). The script decided where travellers push back, so these counts describe the script and not real demand. What the traces add is how the agent behaved at those moments, and a hotel search tool is still the change with the most examples to test it on.
4. **No friction is not satisfaction.** "Never mind, I'll ask the hotel concierge." is `no_friction`, and the traveller left without a table. In `insurance-quote` the agent could not quote and the traveller simply moved on. In `business-day-trip` the agent presented an empty search as an answer about the evening, and the traveller wrote "ok thanks". The label finds complaints, not failures, so it belongs next to other checks and does not replace them.
5. **The dataset needs a review before use.** Six of its 26 examples are wrong flags. `written_as_frustrated` marks the nine to look at.

The dataset is the starting point for the next change: after adding a tool or changing the prompt, the same conversations can be sent again and judged again, and the share of turns with friction compared before and after.

### Limits of the evaluation

- The messages are scripted. They are closer to how people write than the first batch was, but they are still one author's idea of a traveller, and 13 of the 47 conversations were written around something the agent cannot do. The share of turns with friction (26 of 88) says nothing about real travellers.
- The marks are intent, not truth, and the comparison with them is not a measured accuracy. See the note under the comparison above.
- Only the messages written as pushback were checked against the replies before judging. A neutral scripted message can also fit its reply badly; `baggage-fee` turn 2 does.
- Friction is wider than frustration. A polite correction counts as friction, and the dataset mixes both. Separating them needs a second label.
- A first message is never judged, however angry it is.
- The judge sees tool names, not tool results. It can tell that a traveller is unhappy, not whether the assistant's reply was true.
- The result of a turn is not updated when a later turn changes its meaning. Each judgement uses only what came before the message.
- Annotations belong to spans. Running `run_queries.py` again creates new spans without results, and the old results stay on the old spans. The order is: run the queries, export the spans, evaluate, build the dataset.
- The labels of the first batch were identical in two runs of the judge. The wording of the explanations was not. The second batch was judged once.

## Tools

| Tool | What it does | Data source | Key needed |
| --- | --- | --- | --- |
| `search_flights` | Cheapest flights between two places for a date or date range, one-way or round trip | [Kiwi.com public MCP server](https://mcp.kiwi.com) | No |
| `convert_currency` | Converts one or more amounts into another currency and totals them | [ExchangeRate-API](https://www.exchangerate-api.com) open access | No |
| `ask_human` | Asks the traveller for missing details with a short form and ends the turn | None | No |
| `duckduckgo_search` | General web search (part of the original app) | DuckDuckGo | No |

Each of the three new tools lives in its own module under `tools/` with its argument schema, its result schema and its logic. All three return structured output defined by a Pydantic model:

- `search_flights` returns `status` (`ok`, `no_results` or `error`), up to ten `options` sorted cheapest first (price, currency, trip type, outbound and inbound legs with route, local times, duration, stops, airlines and flight numbers, and a booking link), `total_found`, the number of `adults` the prices cover, and a `message` when there are no options. A price is the total for all travellers.
- `convert_currency` returns `status`, the target currency, one entry per amount (rate and converted value), the `total`, the date the rates were published, and the attribution the provider requires.
- `ask_human` returns the `question`, the form `fields` (each with a `label`, a `type` of `date`, `date_range`, `choice` or `text`, the `options` of a dropdown, and whether it is `required`), and the agent's `reason` for asking.

## How It Works

```mermaid
flowchart LR
    S([start]) --> llm_call
    llm_call -- "tool calls" --> tool_node
    llm_call -- "no tool calls" --> E([end])
    tool_node -- "ask_human was called" --> await_user
    tool_node -- "otherwise" --> llm_call
    await_user --> E
```

1. `/chat` receives a message and passes it to the graph together with the earlier messages of that conversation.
2. `llm_call` sends the system prompt, the conversation and the tool definitions to GPT-4o.
3. If the model replies with text before any tool has run, a second model call checks whether that text asks the traveller for details. If it does, it is replaced by an `ask_human` call (see Design Decisions).
4. If the model requests tools, `tool_node` runs every requested call and adds each result to the conversation. A tool that fails produces an error result; it does not end the turn.
5. If one of the calls was `ask_human`, `await_user` ends the turn with the question as the reply, and the page draws the form from that call's output. Otherwise the results go back to `llm_call`, and the loop continues until the model answers without requesting a tool.
6. The reply is returned with the conversation id and the tool calls made for this message.

## API Endpoints

### POST /chat

Send a message to the agent and receive a response.

**Request:**

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "How much is 500 US dollars in Japanese yen?"}'
```

**Response:**

```json
{
  "response": "500 US dollars is about 80,525 Japanese yen at today's reference rate.",
  "conversation_id": "5b0c9f0d6f0e4b7c9a1f2e3d4c5b6a79",
  "tool_calls": [
    {
      "name": "convert_currency",
      "args": { "amounts": [{ "amount": 500, "currency": "USD" }], "to_currency": "JPY" },
      "output": "{\"status\": \"ok\", \"to_currency\": \"JPY\", ...}"
    }
  ]
}
```

- `conversation_id` identifies the conversation. Send it back to continue with the earlier messages as context:

  ```bash
  curl -X POST http://localhost:8000/chat \
    -H "Content-Type: application/json" \
    -d '{"message": "And in euros?", "conversation_id": "5b0c9f0d6f0e4b7c9a1f2e3d4c5b6a79"}'
  ```

  Leave it out to start a new conversation.
- `tool_calls` lists the tools the agent called for this message, in order. `output` is what the tool returned, as the model saw it: JSON text for the structured tools, plain text for web search.

Conversations are kept in the server's memory and are lost when it restarts (with `--reload`, that includes every code change).

### GET /health

Health check endpoint.

```bash
curl http://localhost:8000/health
```

## Tests

```bash
poetry run pytest
```

The tests run offline and never call OpenAI: the model is replaced by a scripted one, and the flight and exchange-rate providers are replaced by recorded or fixed data. They cover the mapping of provider data to the tools' result schemas, date validation, provider failures, the form schema of `ask_human`, the graph's handling of tool errors and of `ask_human`, the check that turns a question written as text into a form, and conversation memory in the API.

`tests/test_run_queries.py` covers the experiment scripts: a conversation's messages are sent in order under one `conversation_id`, the next message follows what the agent did (a form, or any named tool), a failed request ends the conversation and is recorded, a rerun replaces only what it ran, and an export that does not match the run is reported.

`tests/test_frustration.py` covers the evaluation without Phoenix and without a judge model, using an in-memory stand-in for each: the judge is given the conversation before a message and the message apart from it, first messages are not judged, results go on the root span of the turn, a second run judges nothing, a turn the judge fails on gets no annotation and is reported, the dataset holds exactly what the friction filter returns, and conversations outside the recorded run never reach the files under `results/`. One test reads the files in this repository and checks that every result points at a root span of the exported run.

`tests/test_tracing.py` covers the tracing without Phoenix: it collects spans in memory and checks that a request is one trace whose root holds the message and the reply, that a tool call is a `TOOL` span inside that trace, that the turns of a conversation share a session id, that a failed request is recorded as an error, and that spans still waiting are sent when the server stops. All other tests run with tracing off.

## Design Decisions

**Individual tools inside the agent, not an MCP server.** The agent is the only consumer of these tools, so they are ordinary LangChain tools bound to the model in `agent.py`. An MCP server would add a second process and a transport without giving anything back. MCP does appear in one place: Kiwi.com publishes its flight search as a public MCP server, and `search_flights` is a client of it.

**`search_flights` wraps Kiwi's tool instead of exposing it to the model.** Kiwi's `search-flight` tool takes about fifty parameters, returns around 14 KB per search, and its description tells the model to render a Markdown table. Handing that to the agent would cost tokens on every call, give the model more ways to build a bad request, and fight the card layout. The wrapper takes eleven arguments with ISO dates and returns only the cheapest options, each trimmed to the fields a card needs. Conversation history is resent on every turn, so a small result matters.

**The MCP call is a plain HTTP request.** The official `mcp` Python SDK (2.x) requires a newer Starlette than the pinned FastAPI allows, and upgrading the web framework for one outbound request was not worth it. `call_kiwi_search` therefore sends the JSON-RPC `tools/call` request directly and reads the reply, which arrives as a one-event SSE stream. It skips the MCP `initialize` handshake, which this server does not require today. If that changes, this one function is the place to fix.

**`stay_nights` exists because flexible dates produce the wrong trip.** In testing, "5 days in early May" became a departure window and a return window, and the cheapest result paired the last departure with the first return: a two-night trip. Passing the length of stay keeps the trip the length the traveller asked for.

**Failures are results, not exceptions.** Expected failures (provider down, unknown place, a date in the past, an unknown currency code) come back as a result with `status: "error"` and a message the model can act on. Anything unexpected is caught in `run_tool` and returned the same way. The model can then correct the call or tell the traveller what happened, and one flaky provider cannot turn a conversation into an HTTP 500.

**`ask_human` ends the turn; it does not use LangGraph's `interrupt()`.** `interrupt()` pauses a run and needs a checkpointer to resume it, and the traveller's reply would be stored as the tool's return value. Here the reply is an ordinary next message, for three reasons: the conversation history reads naturally (question, then answer), each HTTP request stays one complete run and so one trace, and an evaluation that scores user messages sees the reply as a user message. The question is still a real tool call with structured output, so every clarification is visible in traces and can be counted and evaluated. A question asked in plain text would not be.

**The agent describes the form; the page draws it.** `ask_human` takes one field per missing detail, and the model picks the control for each: a date range for travel dates, a dropdown when the likely answers can be listed and only one applies, a text box otherwise. The schema keeps the form small and valid (one to six fields, four control types, a dropdown needs at least two options); a call that breaks it comes back to the model as a tool error, which the model can correct. A field about the traveller's interests is always optional: the tool's description says so, and the schema sets it that way even if the model marks it required, because a trip can be planned without it. The page renders the fields with the browser's own controls and always adds an optional free-text box, so an answer that fits none of the fields still has a place. Submitting sends one `Label: value` line per filled field, with dates in ISO format, as the next message. The model therefore reads the same text the traveller sees in the conversation, and a client without the page can answer the question with any message.

**Dates can be vague, and the traveller decides that, not the model.** People often know only "some time in March" or "a week in spring". Whether the days are fixed is something the traveller knows and the model does not, so the switch is in the page, inside every date field, and the tool schema has no extra type for it. Flexible mode sends a line such as `Travel dates: flexible, any time from April 2027 to June 2027, for 7 nights`. `search_flights` already takes a departure window and a length of stay, so the agent searches the whole period and plans around the cheapest dates it finds. In test runs GPT-4o did that for 12 of 12 flexible answers, for example `depart_from` 1 April, `depart_to` 30 June, `stay_nights` 7. A period always asks for the trip length, because a window without it lets the search pair any departure with any return. The month list starts with the current month, and the model then searches from the 1st, which is already past; `search_flights` starts such a window today, where a single past day is still an error.

**A question written as text is caught in code, not only by the prompt.** The prompt tells the model to ask only through `ask_human`, and a last line tells it to check its reply before sending. That was not enough. GPT-4o wrote its question as an ordinary reply in 3 of 6 runs of "Plan a weekend trip for me and my partner"; the check line fixed that prompt (8 of 8), and then "Can you plan an itinerary?" failed 4 of 4. Each prompt change fixed the prompts that were measured and no others. So `llm_call` now reviews every text reply written before any tool has returned results in the turn: a second, short model call sees only the draft and is forced to choose between `ask_human` and `keep_reply`. If it chooses the form, the form replaces the draft, which is never stored in the conversation. Three choices in that design came from failures in testing:

- *Every text reply, not only those with a question mark.* A question-mark trigger let one draft through that asked for details without one.
- *Not after tool results.* A flight recommendation that ended with "Do you want me to look at other dates?" was turned into a form. A request for details comes before any tool runs, so replies written from tool results are left alone.
- *The check sees the draft, not the conversation.* Shown the whole conversation, it turned a finished plan into a form in 3 of 3 tries, repeating a form from earlier in the conversation. Shown only the draft, it kept the same plans 3 of 3. Its instruction also says to keep greetings and anything that contains an answer, after "How can I assist you today?" became a form.

With the final version, "Can you plan an itinerary?" produced a form in 4 of 4 runs and three requests for details written as text became forms 3 of 3. Follow-ups after a finished plan stayed text 5 of 5, and of eight finished answers, greetings and thank-yous that contain a question, seven were kept; the eighth, "Hi there! Where would you like to go?", became a one-field form asking for the destination. The cost is one extra, short model call on each reply that uses no tool.

**Exchange rates: one request, cached, any pair derived from it.** Frankfurter was the first candidate but lists only about 30 currencies. ExchangeRate-API's open endpoint covers about 160 and needs no key. Its terms ask clients to cache and to credit the source, and its rates change once a day, so the tool fetches USD-based rates once, keeps them until the provider's next update, and derives every pair from that table. The page shows the required attribution next to each conversion.

**The tool totals a budget so the model does not do arithmetic.** `convert_currency` takes a list of amounts and returns each conversion and the sum.

**The system prompt holds only rules that span tools.** What each tool does and when to use it is in the tool's name, description and argument schema, which the model receives on every call. The system prompt adds what no single tool can say: today's date and how to read a date without a year, when to ask and when to assume, that live facts come from tools, and how to write an answer when the page already shows cards or a table. With four tools this fits in a short prompt, so there is no per-tool "skill" loaded on demand; that pattern earns its cost when there are too many tools or procedures to describe up front.

**Conversation memory lives in `api.py`, not in a LangGraph checkpointer.** The API keeps each conversation's messages in a dictionary and stores a turn only after the agent finishes it, so a failed request changes nothing and can be retried. A checkpointer saves state after every graph step: a run that fails partway leaves a half-finished turn in the conversation, and retrying adds the same user message again. The cost of the simple approach is that history is not shared between server processes and does not survive a restart.

**The response carries the tool calls.** `tool_calls` lets a client show what the agent did, and render flight cards and conversion tables, without a second request. It reports only the calls made for the current message.

**Tracing is switched on in one place.** `tracing.py` calls `phoenix.otel.register(auto_instrument=True)`, which builds the OpenTelemetry pipeline and turns on the OpenInference LangChain instrumentor. LangGraph runs on LangChain's callback system, so every node, model call and tool call becomes a span without tracing code in `agent.py` or in the tools. This is the setup the `phoenix-tracing` skill in the Phoenix repository describes (its setup, sessions and production pages), and the result was checked with the Phoenix CLI, not only in the UI. Only `tracing.py` is specific to Phoenix. `api.py` uses the OpenTelemetry API and OpenInference names, and the tools and the graph have no tracing code at all, so sending the same spans to another OpenTelemetry backend means changing that one file.

**One span is written by hand, around the request.** With auto-instrumentation alone, the root of each trace is the `LangGraph` span, and its input and output are the whole message history as JSON. The `chat` span in `api.py` makes the root what a person would call the turn: the traveller's message in, the reply out. Phoenix shows exactly that in its trace and session lists, and it is the span an evaluation of a turn can be attached to. If the agent raises, the span is closed with status `ERROR` and the exception, so a failed request is a red trace in Phoenix and not only an HTTP 500.

**`conversation_id` is the session id.** `using_session(conversation_id)` puts `session.id` on every span of the request, so Phoenix groups the turns of a conversation in its Sessions tab. This is where ending the turn in `ask_human` pays off: the agent's question and the traveller's answer are two traces in one session, in the order they happened.

**Spans are sent in the background.** `register()` in arize-phoenix-otel 0.17 sends each span as it ends unless `batch=True` is passed (the skill's setup page describes batching as the default; the installed function's default is `False`). Sending each span inside the request is fine while Phoenix is up and very slow when it is not. Measured with a scripted model, so the request itself takes about 3 ms:

| One request | Phoenix running | Phoenix stopped |
| --- | --- | --- |
| Tracing off | 3 ms | 3 ms |
| Each span sent as it ends | 12 ms | 103 to 109 s |
| Batched in the background (used) | 4 ms | 5 ms |

Observability should not be able to take the app down, so the app batches. The cost is that a trace shows up a few seconds after the reply.

**Waiting spans are sent when the server stops.** With batching, finished spans wait up to five seconds in a queue. The tracing library sends the queue when Python exits normally, which did not cover how this server is usually stopped. Tested by stopping the server right after a request: the request's trace reached Phoenix after Ctrl-C without `--reload`, and was lost after Ctrl-C with `--reload`, after an automatic reload, and after `SIGTERM` (what `docker stop` sends). `api.py` therefore flushes the queue in FastAPI's shutdown hook, and the trace arrived in all four cases.

**Tracing is on by default and has one off switch.** The point of the project is to be observed, so a fresh clone traces without configuration. `PHOENIX_TRACING=off` turns it off, and the tests set it so that a test run never writes to a Phoenix that happens to be running.

## Known Limits

- Fares come from one provider (Kiwi.com), with no service guarantee. If it is unreachable the tool reports an error and the agent says so.
- Exchange rates are daily reference rates, not the rate a bank or card charges.
- Conversation history is held in memory and never trimmed, so a very long conversation would eventually exceed the model's context window.
- The model does not always follow the prompt. In test runs it sometimes restated flight details that the cards already show.
- The form is drawn by the web page. Another client of the API receives the same field list in `tool_calls` and has to draw its own controls or answer in plain text.
- A dropdown offers only the agent's options. An answer outside them goes in the free-text box or in a typed reply.
- A tool that returns an error as its result, such as a search for a past date, is a span with status `OK`; the error is in its output. A call whose arguments break the tool's schema never reaches the tool and is a `TOOL` span with status `ERROR`. Span status therefore finds only some failed tool calls; the rest are found by their output. A trace is an `ERROR` trace only when the request itself raises.
- The HTTP calls a tool makes to the fare and exchange-rate providers are not spans of their own. Their time is inside the tool's span.
- The instrumentor records a tool's arguments as Python text (`{'origin': 'London'}`), not JSON. The tool's result is JSON.
- Traces contain the full text of every conversation. That is the point locally; OpenInference has settings such as `OPENINFERENCE_HIDE_INPUTS` and `OPENINFERENCE_HIDE_OUTPUTS` for when it is not.
- Flexible dates go by whole months, up to twelve months ahead. The trip length is a whole number of nights from 1 to 60, and the search uses exactly that number. Anything finer or looser, such as "the first half of May" or "three or four nights", goes in the free-text box or in a typed reply.

## Data Sources

- Flights: [Kiwi.com](https://www.kiwi.com) through its public MCP server.
- Exchange rates: [Rates By Exchange Rate API](https://www.exchangerate-api.com).

## Project Structure

```
se-interview/
├── pyproject.toml   # Poetry dependencies
├── .env.example     # Environment variable template
├── README.md        # This file
├── agent.py         # LangGraph agent: system prompt, nodes, graph
├── api.py           # FastAPI server
├── tracing.py       # Phoenix tracing setup
├── tools/           # One module per tool
│   ├── flights.py       # search_flights
│   ├── currency.py      # convert_currency
│   └── ask_human.py     # ask_human
├── experiments/     # Scripted conversations for tracing and evaluation
│   ├── queries.json     # The conversations
│   ├── run_queries.py   # Sends them through /chat
│   ├── export_spans.py  # Exports the run's spans from Phoenix
│   ├── frustration.py   # Judges user frustration, attaches the results, builds the dataset
│   └── results/         # The recorded run, its spans, the evaluation results and the dataset
├── docs/            # Screenshots used in this file
├── tests/           # Offline tests (pytest)
│   └── fixtures/        # Recorded flight search responses
└── static/          # Web UI served at /
    ├── index.html
    ├── app.css
    ├── app.js
    ├── json-tree.js # The JSON tree used by the details panel
    └── vendor/      # marked and DOMPurify, pinned copies
```
