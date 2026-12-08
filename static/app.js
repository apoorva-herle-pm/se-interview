(() => {
  "use strict";

  const el = (id) => document.getElementById(id);
  const thread = el("thread");
  const turns = el("turns");
  const empty = el("empty");
  const form = el("composer");
  const input = el("input");
  const sendButton = el("send");
  const healthButton = el("health");
  const healthLabel = el("health-label");
  const inspectorBody = el("inspector-body");
  const inspectorClose = el("inspector-close");
  const wide = window.matchMedia("(min-width: 1040px)");

  let conversationId = null; // returned by the first POST /chat and sent back on later turns
  let inFlight = null; // AbortController of the POST /chat that is waiting for a reply
  let selected = null; // the request shown in the details panel
  let drawerOpener = null;
  const detailButtons = []; // { button, exchange } for every "Request details" control

  function node(tag, attrs, ...children) {
    const n = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (key === "class") n.className = value;
      else if (key === "text") n.textContent = value;
      else n.setAttribute(key, value);
    }
    n.append(...children);
    return n;
  }

  const pretty = (value) => JSON.stringify(value, null, 2);

  function formatDuration(ms) {
    return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
  }

  function formatMoney(value, currency) {
    const digits = Number.isInteger(value) ? { minimumFractionDigits: 0, maximumFractionDigits: 0 } : {};
    try {
      return new Intl.NumberFormat(undefined, { style: "currency", currency, ...digits }).format(value);
    } catch {
      return `${value} ${currency}`; // a code the browser does not know
    }
  }

  function formatMinutes(minutes) {
    const hours = Math.floor(minutes / 60);
    const rest = minutes % 60;
    return hours ? `${hours} h ${rest} min` : `${rest} min`;
  }

  // Flight times are local to each airport and carry no time zone, so they are
  // split as text and never passed through Date parsing, which would shift them.
  function splitLocal(timestamp) {
    const [day = "", time = ""] = String(timestamp).split("T");
    return [day, time.slice(0, 5)];
  }

  function utcDay(day) {
    const [year, month, date] = day.split("-").map(Number);
    return Date.UTC(year, month - 1, date);
  }

  function formatDay(day, withWeekday) {
    const options = { day: "numeric", month: "short", timeZone: "UTC" };
    if (withWeekday) options.weekday = "short";
    else options.year = "numeric";
    const time = utcDay(day);
    return Number.isNaN(time) ? day : new Date(time).toLocaleDateString(undefined, options);
  }

  function httpsUrl(value) {
    try {
      const url = new URL(value);
      return url.protocol === "https:" ? url.href : null;
    } catch {
      return null;
    }
  }

  function parsedOutput(call) {
    try {
      const value = JSON.parse(call.output);
      return value !== null && typeof value === "object" ? value : null;
    } catch {
      return null;
    }
  }

  /* HTTP. Every call is kept as a record so the details panel can show it. */

  function newExchange(method, path, body) {
    return { method, path, body: body || null, pending: true, ok: false, status: null, statusText: "", ms: null, text: "" };
  }

  async function perform(exchange, signal) {
    const started = performance.now();
    try {
      const res = await fetch(exchange.path, {
        method: exchange.method,
        headers: exchange.body ? { "Content-Type": "application/json" } : undefined,
        body: exchange.body ? JSON.stringify(exchange.body) : undefined,
        signal,
      });
      exchange.status = res.status;
      exchange.statusText = res.statusText;
      exchange.ok = res.ok;
      exchange.text = await res.text();
      try {
        exchange.json = JSON.parse(exchange.text);
      } catch {
        // Error pages are not always JSON; the raw text is shown instead.
      }
    } catch (err) {
      if (err.name === "AbortError") exchange.aborted = true;
      else exchange.networkError = err.message || String(err);
    }
    exchange.ms = performance.now() - started;
    exchange.pending = false;
    return exchange;
  }

  function describeFailure(exchange) {
    if (exchange.networkError) {
      return `No response from ${location.origin}. Check that the server is running.`;
    }
    const detail = exchange.json && exchange.json.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail) && detail.length) {
      const problems = detail.map((d) => `${(d.loc || []).join(".")}: ${d.msg}`).join("; ");
      return `The server rejected the request (${problems}).`;
    }
    if (exchange.status >= 500) {
      return `The server returned ${exchange.status} ${exchange.statusText}. The traceback is in the terminal running uvicorn.`;
    }
    if (!exchange.ok) return `The server returned ${exchange.status} ${exchange.statusText}.`;
    return "The server replied, but the body has no response field.";
  }

  /* Answers */

  const PROSE = {
    ALLOWED_TAGS: [
      "a", "blockquote", "br", "code", "del", "em", "h1", "h2", "h3", "h4", "h5", "h6", "hr",
      "li", "ol", "p", "pre", "strong", "table", "tbody", "td", "th", "thead", "tr", "ul",
    ],
    ALLOWED_ATTR: ["href", "title", "start"],
  };

  DOMPurify.addHook("afterSanitizeAttributes", (n) => {
    if (n.tagName === "A") {
      n.setAttribute("target", "_blank");
      n.setAttribute("rel", "noopener noreferrer");
    }
  });

  // Answers quote web search results, so the rendered HTML is sanitized
  // against a short allow-list before it reaches the page.
  function renderMarkdown(text) {
    const prose = node("div", { class: "prose" });
    prose.innerHTML = DOMPurify.sanitize(marked.parse(text), PROSE);
    return prose;
  }

  function copyButton(text) {
    const copy = node("button", { class: "text-button", type: "button", text: "Copy" });
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(text);
        copy.textContent = "Copied";
      } catch {
        copy.textContent = "Copy failed";
      }
      setTimeout(() => {
        copy.textContent = "Copy";
      }, 1500);
    });
    return copy;
  }

  function block(title, text) {
    return node(
      "section",
      { class: "block" },
      node("div", { class: "block-head" }, node("span", { class: "block-title", text: title }), copyButton(text)),
      node("pre", { class: "code", tabindex: "0", text }),
    );
  }

  // A block that shows a JSON object or list as a tree that opens and closes.
  // Copy still gives the JSON as text.
  function jsonBlock(title, value, openDepth) {
    const tree = jsonTree(value, openDepth);
    const actions = node("div", { class: "block-actions" });
    if (tree.querySelector("details")) {
      for (const [text, open] of [["Expand all", true], ["Collapse all", false]]) {
        const button = node("button", { class: "text-button", type: "button", text });
        button.addEventListener("click", () => jsonTree.setAllOpen(tree, open));
        actions.append(button);
      }
    }
    actions.append(copyButton(pretty(value)));
    return node(
      "section",
      { class: "block" },
      node("div", { class: "block-head" }, node("span", { class: "block-title", text: title }), actions),
      node("div", { class: "code tree" }, tree),
    );
  }

  const isJsonTree = (value) => value !== null && typeof value === "object";

  function renderStep(call) {
    const args = call.args && typeof call.args === "object" ? call.args : {};
    const output = parsedOutput(call);
    const preview = Object.entries(args)
      .map(([key, value]) => `${key}: ${JSON.stringify(value)}`)
      .join(", ");
    return node(
      "li",
      null,
      node(
        "details",
        { class: "step" },
        node(
          "summary",
          null,
          node("span", { class: "step-label", text: "Called" }),
          node("span", { class: "step-name", text: call.name }),
          node("span", { class: "step-args", text: preview }),
        ),
        node(
          "div",
          { class: "step-body" },
          jsonBlock("Arguments", args, 2),
          output ? jsonBlock("Output", output, 2) : block("Output", call.output == null ? "(no output)" : call.output),
        ),
      ),
    );
  }

  function detailsButton(exchange) {
    const button = node("button", { class: "text-button", type: "button", "aria-pressed": "false", text: "Request details" });
    button.addEventListener("click", () => select(exchange, true));
    detailButtons.push({ button, exchange });
    return button;
  }

  /* Views for the structured output of specific tools */

  function renderLeg(leg) {
    const route = Array.isArray(leg.route) ? leg.route : [];
    const [departDay, departTime] = splitLocal(leg.departure);
    const [arriveDay, arriveTime] = splitLocal(leg.arrival);
    const arrival = node("span", null, `${arriveTime} ${route[route.length - 1] || ""}`);
    const daysLater = Math.round((utcDay(arriveDay) - utcDay(departDay)) / 86400000);
    if (daysLater > 0) {
      arrival.append(node("sup", { title: `Arrives ${daysLater} day${daysLater === 1 ? "" : "s"} later`, text: `+${daysLater}` }));
    }
    const via = route.slice(1, -1);
    const stops =
      leg.stops === 0 ? "Nonstop" : `${leg.stops} stop${leg.stops === 1 ? "" : "s"}${via.length ? ` (${via.join(", ")})` : ""}`;
    return node(
      "div",
      { class: "leg" },
      node("span", { class: "leg-date", text: formatDay(departDay, true) }),
      node(
        "span",
        { class: "leg-times" },
        `${departTime} ${route[0] || ""}`,
        node("span", { class: "leg-arrow", role: "img", "aria-label": "to", text: "→" }),
        arrival,
      ),
      node("span", { class: "leg-meta", text: `${formatMinutes(leg.duration_minutes)} · ${stops}` }),
    );
  }

  function renderFlight(option) {
    const legs = [option.outbound, option.inbound].filter(Boolean);
    const airlines = [...new Set(legs.flatMap((leg) => leg.airlines || []))].join(", ");
    const foot = node(
      "div",
      { class: "flight-foot" },
      node("span", { text: option.trip_type === "return" ? "Round trip" : "One way" }),
    );
    // The link comes from tool output, not from sanitized Markdown, so it is checked here.
    const url = httpsUrl(option.booking_url);
    if (url) foot.append(node("a", { href: url, target: "_blank", rel: "noopener noreferrer", text: "View on Kiwi.com" }));
    return node(
      "li",
      { class: "flight" },
      node(
        "div",
        { class: "flight-head" },
        node("span", { class: "flight-airline", text: airlines || "Airline not listed" }),
        node("span", { class: "flight-price", text: formatMoney(option.price, option.currency) }),
      ),
      ...legs.map(renderLeg),
      foot,
    );
  }

  function renderFlights(result) {
    const options = Array.isArray(result.options) ? result.options : [];
    const count =
      result.total_found > options.length
        ? `Cheapest ${options.length} of ${result.total_found} found.`
        : `${options.length} found.`;
    const covers = result.adults > 1 ? ` Each price is the total for ${result.adults} adults.` : "";
    return node(
      "section",
      { class: "flights", "aria-label": "Flight options" },
      node("ul", null, ...options.map(renderFlight)),
      node("p", { class: "source-note", text: `${count}${covers} Fares from ${result.source || "Kiwi.com"}; they can change before booking.` }),
    );
  }

  function renderConversion(result) {
    const conversions = Array.isArray(result.conversions) ? result.conversions : [];
    const rows = conversions.map((item) =>
      node(
        "tr",
        null,
        node("td", { text: item.label || "Amount" }),
        node("td", { class: "num", text: formatMoney(item.amount, item.currency) }),
        node("td", { class: "num", text: formatMoney(item.converted, result.to_currency) }),
      ),
    );
    const table = node("table", null, node("tbody", null, ...rows));
    if (rows.length > 1) {
      table.append(
        node(
          "tfoot",
          null,
          node(
            "tr",
            null,
            node("th", { scope: "row", text: "Total" }),
            node("td"),
            node("td", { class: "num", text: formatMoney(result.total, result.to_currency) }),
          ),
        ),
      );
    }
    return node(
      "section",
      { class: "conversion", "aria-label": "Currency conversion" },
      node("div", { class: "conversion-box" }, table),
      node(
        "p",
        { class: "source-note" },
        `Reference rates from ${formatDay(result.rates_date || "", false)}. `,
        // Attribution is a condition of the provider's free tier.
        node("a", { href: "https://www.exchangerate-api.com", target: "_blank", rel: "noopener noreferrer", text: "Rates By Exchange Rate API" }),
      ),
    );
  }

  /* The form the agent asks for through ask_human */

  let formFieldCount = 0;

  function localToday() {
    const now = new Date();
    return new Date(now.getTime() - now.getTimezoneOffset() * 60000).toISOString().slice(0, 10);
  }

  // The next twelve months by name, starting with the current one.
  function comingMonths() {
    const format = new Intl.DateTimeFormat("en", { month: "long", year: "numeric" });
    const now = new Date();
    return Array.from({ length: 12 }, (_, i) => format.format(new Date(now.getFullYear(), now.getMonth() + i, 1)));
  }

  // The longest stay search_flights accepts (stay_nights in tools/flights.py).
  const MAX_NIGHTS = 60;

  function dropdown(id, placeholder, options) {
    const control = node("select", { id }, node("option", { value: "", text: placeholder }));
    for (const [value, text] of options) control.append(node("option", { value: String(value), text }));
    return control;
  }

  // A date or date-range field. The traveller may know the exact days or only
  // a rough period ("some time in March", "a week between April and June"),
  // so the field has two modes and only the one on screen is sent.
  function dateField(field, id, required, label) {
    const isRange = field.type === "date_range";

    const start = node("input", { type: "date", id, min: localToday() });
    start.required = required;
    const exact = node("div", { class: "range" }, start);
    let end = null;
    if (isRange) {
      end = node("input", { type: "date", min: localToday(), "aria-label": `${field.label}, end date` });
      end.required = required;
      start.setAttribute("aria-label", `${field.label}, start date`);
      const check = () => {
        if (start.value) end.min = start.value;
        const reversed = start.value && end.value && end.value < start.value;
        end.setCustomValidity(reversed ? "The end date must be on or after the start date." : "");
      };
      start.addEventListener("change", check);
      end.addEventListener("change", check);
      exact.append(node("span", { text: "to" }), end);
    }

    const months = comingMonths();
    const monthOptions = months.map((month, index) => [index, month]);
    const earliest = dropdown(`${id}-earliest`, "Choose", monthOptions);
    const latest = dropdown(`${id}-latest`, "Same month", monthOptions);
    // A period without a trip length would let a search pair any departure with
    // any return, so a range always asks for the number of nights.
    const nights = isRange
      ? node("input", { type: "number", id: `${id}-nights`, min: "1", max: String(MAX_NIGHTS), step: "1", inputmode: "numeric" })
      : null;
    earliest.required = required;
    if (nights) nights.required = required;
    earliest.addEventListener("change", () => {
      const first = earliest.value === "" ? -1 : Number(earliest.value);
      for (const option of latest.options) option.disabled = option.value !== "" && Number(option.value) <= first;
      if (latest.value !== "" && Number(latest.value) <= first) latest.value = "";
      if (nights) nights.required = required || earliest.value !== "";
    });
    const labelled = (text, control) => node("div", { class: "sub" }, node("label", { for: control.id, text }), control);
    const rough = node("div", { class: "rough" }, labelled("Earliest month", earliest), labelled("Latest month", latest));
    if (nights) {
      rough.append(
        node(
          "div",
          { class: "sub" },
          node("label", { for: nights.id, text: "Trip length" }),
          node("div", { class: "unit" }, nights, node("span", { text: "nights" })),
        ),
      );
    }

    const mode = (value, text) => {
      const input = node("input", { type: "radio", name: `${id}-mode`, value });
      return { input, label: node("label", null, input, node("span", { text })) };
    };
    const exactMode = mode("exact", isRange ? "Exact dates" : "Exact date");
    const flexibleMode = mode("flexible", "Flexible");
    exactMode.input.checked = true;
    const setMode = () => {
      const flexible = flexibleMode.input.checked;
      exact.hidden = flexible;
      rough.hidden = !flexible;
      // Disabled controls take no part in validation, so the hidden mode cannot block sending.
      for (const control of exact.querySelectorAll("input")) control.disabled = flexible;
      for (const control of rough.querySelectorAll("select, input")) control.disabled = !flexible;
    };
    exactMode.input.addEventListener("change", setMode);
    flexibleMode.input.addEventListener("change", setMode);
    setMode();

    const modes = node(
      "div",
      { class: "modes", role: "radiogroup", "aria-label": `${field.label}: exact or flexible` },
      exactMode.label,
      flexibleMode.label,
    );
    const element = node("div", { class: "field" }, node("div", { class: "field-head" }, label, modes), exact, rough);

    const read = () => {
      if (!flexibleMode.input.checked) {
        if (!isRange) return start.value;
        if (start.value && end.value) return `${start.value} to ${end.value}`;
        return start.value || end.value;
      }
      if (earliest.value === "") return "";
      const from = months[Number(earliest.value)];
      const period = latest.value === "" ? `any time in ${from}` : `any time from ${from} to ${months[Number(latest.value)]}`;
      const stay = nights && nights.value ? `, for ${nights.value} ${nights.value === "1" ? "night" : "nights"}` : "";
      return `flexible, ${period}${stay}`;
    };
    return { element, read };
  }

  // Builds one labelled control and returns { element, read }, where read()
  // gives the answer as text, or "" when the field was left empty.
  function formField(field) {
    const id = `field-${++formFieldCount}`;
    const required = field.required !== false;
    const label = node("label", { for: id, text: field.label });
    if (!required) label.append(node("span", { class: "optional", text: " (optional)" }));
    if (field.type === "date" || field.type === "date_range") return dateField(field, id, required, label);

    let control;
    if (field.type === "choice" && Array.isArray(field.options) && field.options.length) {
      control = dropdown(id, "Choose", field.options.map((option) => [option, option]));
    } else {
      control = node("input", { type: "text", id, autocomplete: "off" });
    }
    control.required = required;
    return { element: node("div", { class: "field" }, label, control), read: () => control.value.trim() };
  }

  // Submitting sends the answers as the next message, one "Label: value" line
  // per field, so the conversation and its trace show exactly what was answered.
  function renderQuestionForm(fields) {
    const built = fields.map((field) => ({ label: field.label, ...formField(field) }));
    const extraId = `field-${++formFieldCount}`;
    const extra = node("textarea", { id: extraId, rows: "2" });
    const form = node(
      "form",
      { class: "ask-form" },
      ...built.map((field) => field.element),
      node(
        "div",
        { class: "field" },
        node("label", { for: extraId }, "Anything else", node("span", { class: "optional", text: " (optional)" })),
        extra,
      ),
      node("div", { class: "form-actions" }, node("button", { class: "primary", type: "submit", text: "Send answers" })),
    );
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      if (inFlight) return;
      const lines = built.map((field) => [field.label, field.read()]).filter(([, value]) => value);
      if (extra.value.trim()) lines.push(["Anything else", extra.value.trim()]);
      if (lines.length) send(lines.map(([label, value]) => `${label}: ${value}`).join("\n"));
    });
    return form;
  }

  function renderAnswer(exchange) {
    const { response } = exchange.json;
    const calls = Array.isArray(exchange.json.tool_calls) ? exchange.json.tool_calls : [];
    const parts = [];
    const fields = [];
    if (calls.length) {
      parts.push(node("ul", { class: "steps", "aria-label": "Tool calls" }, ...calls.map(renderStep)));
    }
    for (const call of calls) {
      const output = parsedOutput(call);
      if (!output) continue;
      if (call.name === "search_flights" && output.status === "ok") parts.push(renderFlights(output));
      if (call.name === "convert_currency" && output.status === "ok") parts.push(renderConversion(output));
      if (call.name === "ask_human" && Array.isArray(output.fields)) fields.push(...output.fields);
    }
    parts.push(response.trim() ? renderMarkdown(response) : node("p", { class: "pending", text: "The agent returned an empty answer." }));
    if (fields.length) parts.push(renderQuestionForm(fields));
    parts.push(
      node("div", { class: "reply-meta" }, node("span", { text: formatDuration(exchange.ms) }), detailsButton(exchange)),
    );
    return parts;
  }

  function renderFailure(exchange, retry) {
    const retryButton = node("button", { class: "outline retry", type: "button", text: "Try again" });
    retryButton.addEventListener("click", retry);
    return node(
      "div",
      { class: "failure", role: "alert" },
      node("p", { class: "failure-title", text: "The request failed" }),
      node("p", { class: "failure-text", text: describeFailure(exchange) }),
      node("div", { class: "failure-actions" }, retryButton, detailsButton(exchange)),
    );
  }

  /* Conversation */

  function syncSend() {
    sendButton.disabled = Boolean(inFlight) || !input.value.trim();
  }

  function send(text) {
    if (inFlight) return;
    empty.hidden = true;
    // The conversation is moving on: an earlier failed message can no longer be
    // retried in place, because its answer would land out of order in the conversation.
    // A form from an earlier question is answered or superseded by this message.
    for (const stale of turns.querySelectorAll(".retry, .ask-form")) stale.remove();
    const reply = node("div", { class: "reply" });
    const turn = node("article", { class: "turn" }, node("div", { class: "user-msg", text }), reply);
    turns.append(turn);
    runTurn(text, turn, reply);
  }

  async function runTurn(text, turn, reply) {
    if (inFlight) return;
    const controller = new AbortController();
    inFlight = controller;
    syncSend();

    const body = conversationId ? { message: text, conversation_id: conversationId } : { message: text };
    const exchange = newExchange("POST", "/chat", body);
    const started = performance.now();
    const elapsed = node("span", { class: "pending-time", "aria-hidden": "true" });
    reply.replaceChildren(node("p", { class: "pending" }, "Waiting for the agent", elapsed));
    const timer = setInterval(() => {
      elapsed.textContent = ` · ${Math.floor((performance.now() - started) / 1000)} s`;
    }, 1000);
    select(exchange, false);
    thread.scrollTop = thread.scrollHeight;

    await perform(exchange, controller.signal);
    clearInterval(timer);
    if (exchange.aborted) return; // the conversation was reset while this was waiting
    inFlight = null;
    syncSend();

    if (exchange.ok && exchange.json && typeof exchange.json.response === "string") {
      conversationId = exchange.json.conversation_id || conversationId;
      reply.replaceChildren(...renderAnswer(exchange));
      // A form is the next thing to fill in, unless a message is already being typed.
      const firstControl = reply.querySelector('.ask-form input:not([type="radio"]), .ask-form select');
      if (firstControl && !input.value) firstControl.focus({ preventScroll: true });
    } else {
      reply.replaceChildren(renderFailure(exchange, () => runTurn(text, turn, reply)));
    }
    if (selected === exchange) select(exchange, false);

    // Keep the question in view when the answer is taller than the window.
    if (turn.offsetHeight > thread.clientHeight) turn.scrollIntoView({ block: "start" });
    else thread.scrollTop = thread.scrollHeight;
  }

  function reset() {
    if (inFlight) inFlight.abort();
    inFlight = null;
    conversationId = null;
    turns.replaceChildren();
    detailButtons.length = 0;
    empty.hidden = false;
    select(null, false);
    syncSend();
    input.focus();
  }

  /* Request details */

  function statusOf(exchange) {
    if (exchange.pending) return { text: "Waiting for the response", kind: "wait" };
    if (exchange.networkError) return { text: "No response", kind: "bad" };
    return { text: `${exchange.status} ${exchange.statusText}`.trim(), kind: exchange.ok ? "ok" : "bad" };
  }

  function curlFor(exchange) {
    const url = location.origin + exchange.path;
    if (!exchange.body) return `curl ${url}`;
    const data = JSON.stringify(exchange.body).replace(/'/g, `'\\''`);
    return `curl -X ${exchange.method} ${url} \\\n  -H "Content-Type: application/json" \\\n  -d '${data}'`;
  }

  function responseBlock(exchange) {
    // The response to /chat nests each tool call three levels down, so that much starts open.
    if (isJsonTree(exchange.json)) return jsonBlock("Response body", exchange.json, 3);
    if (exchange.networkError) return block("Response body", exchange.networkError);
    return block("Response body", exchange.text || "(empty body)");
  }

  function renderInspector() {
    if (!selected) {
      inspectorBody.replaceChildren(
        node("p", {
          class: "inspector-empty",
          text: "Send a message, or select the API status, to see the HTTP request and its response here.",
        }),
      );
      return;
    }
    const status = statusOf(selected);
    const line = node(
      "div",
      { class: "request-line" },
      node("span", { class: "endpoint", text: `${selected.method} ${selected.path}` }),
      node("span", { class: "status", "data-kind": status.kind, text: status.text }),
    );
    if (selected.ms != null) line.append(node("span", { class: "duration", text: formatDuration(selected.ms) }));

    const parts = [line];
    if (selected.body) parts.push(jsonBlock("Request body", selected.body, 2));
    if (!selected.pending) parts.push(responseBlock(selected));
    parts.push(block("curl", curlFor(selected)));
    inspectorBody.replaceChildren(...parts);
  }

  function select(exchange, reveal) {
    selected = exchange;
    renderInspector();
    for (const entry of detailButtons) {
      entry.button.setAttribute("aria-pressed", String(entry.exchange === exchange));
    }
    if (reveal && !wide.matches) openDrawer();
  }

  function openDrawer() {
    drawerOpener = document.activeElement;
    document.body.classList.add("inspector-open");
    inspectorClose.focus();
  }

  function closeDrawer() {
    if (!document.body.classList.contains("inspector-open")) return;
    document.body.classList.remove("inspector-open");
    if (drawerOpener && drawerOpener.isConnected) drawerOpener.focus();
  }

  /* API status */

  async function checkHealth(reveal) {
    const exchange = newExchange("GET", "/health");
    if (reveal) select(exchange, true);
    await perform(exchange);
    const up = exchange.ok && exchange.json && exchange.json.status === "ok";
    healthButton.dataset.state = up ? "ok" : "down";
    healthLabel.textContent = up ? "API online" : exchange.networkError ? "API unreachable" : "API unhealthy";
    if (selected === exchange) renderInspector();
  }

  /* Wiring */

  function autosize() {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 200)}px`;
  }

  input.addEventListener("input", () => {
    autosize();
    syncSend();
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const text = input.value.trim();
    if (!text || inFlight) return;
    input.value = "";
    autosize();
    send(text);
  });

  el("examples").addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (button) send(button.textContent);
  });

  el("new-chat").addEventListener("click", reset);
  healthButton.addEventListener("click", () => checkHealth(true));
  inspectorClose.addEventListener("click", closeDrawer);
  el("backdrop").addEventListener("click", closeDrawer);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeDrawer();
  });
  wide.addEventListener("change", () => document.body.classList.remove("inspector-open"));

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) checkHealth(false);
  });
  setInterval(() => {
    if (!document.hidden) checkHealth(false);
  }, 20000);

  renderInspector();
  checkHealth(false);
  input.focus();
})();
