require("dotenv").config();

const express = require("express");
const cors = require("cors");
const http = require("http");
const WebSocket = require("ws");
const { GoogleGenAI } = require("@google/genai");

const app = express();

const PORT = Number(process.env.PORT || 3001);

const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
const SARVAM_API_KEY = process.env.SARVAM_API_KEY;

const GEMINI_MODEL =
  process.env.GEMINI_MODEL || "gemini-3.6-flash";

const SARVAM_STT_MODEL =
  process.env.SARVAM_STT_MODEL || "saaras:v3";

const SARVAM_TTS_MODEL =
  process.env.SARVAM_TTS_MODEL || "bulbul:v3";

const SARVAM_EN_SPEAKER =
  process.env.SARVAM_EN_SPEAKER || "shubh";

const SARVAM_HI_SPEAKER =
  process.env.SARVAM_HI_SPEAKER || "priya";



app.use(
  cors({
    origin: true,
    credentials: false,
  })
);

app.use(
  express.json({
    limit: "50mb",
  })
);



const gemini = GEMINI_API_KEY
  ? new GoogleGenAI({
      apiKey: GEMINI_API_KEY,
    })
  : null;




let geminiQuotaExhaustedUntil = 0;

function isGeminiQuotaExhausted() {
  return Date.now() < geminiQuotaExhaustedUntil;
}

function markGeminiQuotaExhausted(retryDelaySeconds) {

  const cooldownMs = retryDelaySeconds
    ? retryDelaySeconds * 1000
    : 15 * 60 * 1000;

  geminiQuotaExhaustedUntil = Date.now() + cooldownMs;

  console.warn(
    `🚫 Gemini quota exhausted. Skipping Gemini calls for ${Math.round(
      cooldownMs / 1000
    )}s.`
  );
}




const EMPTY_HEALTH_STATE = {
  name: "",
  mainConcern: "",
  symptoms: [],
  duration: "",
  temperature: "",
  severity: "Not assessed",
  associatedSymptoms: [],
  medicationsTried: [],
  additionalNotes: "",
  emergencyWarning: false,
};




function cleanText(text = "") {
  return String(text)
    .replace(/[\*_#`~]/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function sendJSON(ws, payload) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

function uniqueStrings(arr = []) {
  if (!Array.isArray(arr)) {
    return [];
  }
  return [
    ...new Set(
      arr.map((x) => cleanText(x)).filter(Boolean)
    ),
  ];
}




const hindiWords = new Set([
  "mujhe","mera","meri","mere","hai","hain","ho","raha","rahi","rahe",
  "se","mein","me","ko","ka","ki","ke","dard","bukhar","khansi","pet",
  "ulti","kab","kitne","din","tak","bahut","thoda","zyada","saans",
  "gala","aap","aapka","aapki","aapke","kya","kyun","kahan","abhi",
  "kal","aaj","par","parso","subah","raat","dawai","dawa","tablet",
  "lene","li","liya","hoon","hun","hota","hoti","hua","hue","nahi",
  "nahin","theek","thik","tez","kam","jyada","sardi","zukaam","jukaam",
  "kamzori","chakkar","jalan","sujan","aur","bhi","bas","sir","sar",
  "pair","gale","dikkat","problem","takleef",
]);

function detectLanguage(text = "") {
  const value = String(text).trim();

  if (!value) {
    return "English";
  }

  if (/[\u0900-\u097F]/.test(value)) {
    return "Hindi";
  }

  const words = value
    .toLowerCase()
    .replace(/[.,!?;:'"()[\]{}\-]/g, " ")
    .split(/\s+/)
    .filter(Boolean);

  if (!words.length) {
    return "English";
  }

  let hindiCount = 0;

  for (const word of words) {
    if (hindiWords.has(word)) {
      hindiCount++;
    }
  }

  if (hindiCount >= 1 && (words.length <= 5 || hindiCount >= 2)) {
    return "Hindi";
  }

  return "English";
}



function normalizeConversation(items = []) {
  if (!Array.isArray(items)) {
    return [];
  }

  return items
    .map((item) => {
      const role =
        item?.role ||
        (item?.sender === "ai" || item?.sender === "assistant"
          ? "assistant"
          : "user");

      const content = cleanText(item?.content || item?.text || "");

      if (!content) {
        return null;
      }

      return {
        role: role === "assistant" ? "assistant" : "user",
        content,
      };
    })
    .filter(Boolean);
}



function safeParseJSON(text) {
  if (!text) {
    return null;
  }

  let cleaned = String(text).trim();

  cleaned = cleaned
    .replace(/^```json\s*/i, "")
    .replace(/^```\s*/i, "")
    .replace(/\s*```$/i, "")
    .trim();

  try {
    return JSON.parse(cleaned);
  } catch (_) {}

  const start = cleaned.indexOf("{");
  const end = cleaned.lastIndexOf("}");

  if (start !== -1 && end !== -1 && end > start) {
    const jsonPart = cleaned.slice(start, end + 1);
    try {
      return JSON.parse(jsonPart);
    } catch (_) {}
  }

  return null;
}




function normalizeHealthState(state = {}) {
  const source = state || {};

  return {
    name: typeof source.name === "string" ? cleanText(source.name) : "",

    mainConcern:
      typeof source.mainConcern === "string"
        ? cleanText(source.mainConcern)
        : "",

    symptoms: uniqueStrings(source.symptoms),

    duration:
      typeof source.duration === "string" ? cleanText(source.duration) : "",

    temperature:
      typeof source.temperature === "string"
        ? cleanText(source.temperature)
        : "",

    severity:
      typeof source.severity === "string" && source.severity.trim()
        ? cleanText(source.severity)
        : "Not assessed",

    associatedSymptoms: uniqueStrings(source.associatedSymptoms),

    medicationsTried: uniqueStrings(source.medicationsTried),

    additionalNotes:
      typeof source.additionalNotes === "string"
        ? cleanText(source.additionalNotes)
        : "",

    emergencyWarning: Boolean(source.emergencyWarning),
  };
}


function mergeHealthState(
  previous = EMPTY_HEALTH_STATE,
  incoming = EMPTY_HEALTH_STATE
) {
  const oldState = normalizeHealthState(previous);
  const newState = normalizeHealthState(incoming);

  return {
    name: newState.name || oldState.name,

    mainConcern: newState.mainConcern || oldState.mainConcern,

    symptoms: uniqueStrings([...oldState.symptoms, ...newState.symptoms]),

    duration: newState.duration || oldState.duration,

    temperature: newState.temperature || oldState.temperature,

    severity:
      newState.severity !== "Not assessed"
        ? newState.severity
        : oldState.severity,

    associatedSymptoms: uniqueStrings([
      ...oldState.associatedSymptoms,
      ...newState.associatedSymptoms,
    ]),

    medicationsTried: uniqueStrings([
      ...oldState.medicationsTried,
      ...newState.medicationsTried,
    ]),

    additionalNotes: [oldState.additionalNotes, newState.additionalNotes]
      .filter(Boolean)
      .join(" "),

    emergencyWarning: oldState.emergencyWarning || newState.emergencyWarning,
  };
}



function isNegativeAnswer(text = "") {
  const lower = cleanText(text).toLowerCase();

  return (
    /\b(no|nope|none|nothing|not|nah)\b/i.test(lower) ||
    /\b(no other|nothing else|no more|thats all|that's all)\b/i.test(lower) ||
    /\b(bas yahi|bas itna|bas yahi hai|aur kuch nahi|aur nahi)\b/i.test(
      lower
    ) ||
    /\b(nahi hai|nahi h|nahin hai)\b/i.test(lower)
  );
}

function isAffirmativeAnswer(text = "") {
  const lower = cleanText(text).toLowerCase();

  return /^(yes|yeah|yep|haan|han|ji|bilkul|yes i do)\b/i.test(lower);
}


function extractName(text = "") {
  const value = cleanText(text);

  if (!value) {
    return "";
  }

  let match = value.match(
    /^(?:my name is|i am|i'm|name is)\s+([a-zA-Z][a-zA-Z .'-]{1,40})$/i
  );

  if (match?.[1]) {
    return cleanText(match[1]);
  }

  if (
    /^[a-zA-Z][a-zA-Z .'-]{1,30}$/.test(value) &&
    value.split(/\s+/).length <= 3
  ) {
    const badWords = new Set([
      "fever","cough","pain","headache","yes","no","hello","hi","okay","ok",
    ]);

    if (!badWords.has(value.toLowerCase())) {
      return value;
    }
  }

  return "";
}

function updateHealthStateFromText(previous, userText) {
  const oldState = normalizeHealthState(previous);

  const state = {
    ...oldState,
    symptoms: [...oldState.symptoms],
    associatedSymptoms: [...oldState.associatedSymptoms],
    medicationsTried: [...oldState.medicationsTried],
  };

  const text = cleanText(userText);
  const lower = text.toLowerCase();

  if (!text) {
    return state;
  }


  if (!state.name) {
    const name = extractName(text);
    if (name) {
      state.name = name;
    }
  }


  if (!state.mainConcern) {
    if (/\b(fever|bukhar)\b/i.test(lower)) {
      state.mainConcern = "Fever";
    } else if (/\b(cough|khansi)\b/i.test(lower)) {
      state.mainConcern = "Cough";
    } else if (
      /\b(headache|head pain|sir dard|sar dard)\b/i.test(lower)
    ) {
      state.mainConcern = "Headache";
    } else if (/\b(stomach|pet|abdominal)\b/i.test(lower)) {
      state.mainConcern = "Stomach discomfort/pain";
    } else if (
      /\b(chest pain|chest tightness|seene mein dard|seene me dard)\b/i.test(
        lower
      )
    ) {
      state.mainConcern = "Chest pain/tightness";
    } else if (/\b(pain|dard)\b/i.test(lower)) {
      state.mainConcern = "Pain";
    }
  }


  const symptomMap = [
    [/\b(fever|bukhar)\b/i, "Fever"],
    [/\b(cough|khansi)\b/i, "Cough"],
    [/\b(chills|thand|thand lag|kapkapi)\b/i, "Chills"],
    [/\b(vomit|vomiting|ulti)\b/i, "Nausea/vomiting"],
    [/\b(nausea|ji michlana)\b/i, "Nausea"],
    [
      /\b(breathless|breathing difficulty|difficulty breathing|saans ki dikkat|saans lene me dikkat)\b/i,
      "Breathing difficulty",
    ],
    [
      /\b(chest pain|chest tightness|seene mein dard|seene me dard)\b/i,
      "Chest pain/tightness",
    ],
    [
      /\b(headache|head pain|sir dard|sar dard)\b/i,
      "Headache",
    ],
    [
      /\b(body ache|body pain|badan dard|poore badan me dard)\b/i,
      "Body ache",
    ],
    [/\b(diarrhea|loose motion|dast)\b/i, "Diarrhea"],
    [
      /\b(sore throat|gala dard|gale mein dard|gale me dard|gala kharab)\b/i,
      "Sore throat",
    ],
    [
      /\b(runny nose|naak behna|sardi|jukaam|zukaam)\b/i,
      "Runny nose/cold",
    ],
    [/\b(dizziness|chakkar)\b/i, "Dizziness"],
    [/\b(weakness|kamzori)\b/i, "Weakness"],
    [/\b(fatigue|thakan)\b/i, "Fatigue"],
    [/\b(sleep|neend)\b/i, "Sleep disturbance"],
    [/\b(abdominal pain|stomach pain|pet dard)\b/i, "Abdominal pain"],
    [/\b(joint pain|joints pain|jodo me dard)\b/i, "Joint pain"],
    [/\b(muscle pain|muscle ache)\b/i, "Muscle pain"],
  ];

  for (const [pattern, label] of symptomMap) {
    if (pattern.test(text) && !state.symptoms.includes(label)) {
      state.symptoms.push(label);
    }
  }

  /* DURATION */
  const durationPatterns = [
    /for\s+(\d+(?:\.\d+)?\s*(?:day|days|week|weeks|hour|hours|month|months))/i,
    /since\s+(.+?)(?:\s+(?:and|with|but)\b|$)/i,
    /(\d+)\s*(?:din|days|day)\s*(?:se|for)?/i,
    /(\d+)\s*(?:hafte|hafta|weeks|week)\s*(?:se|for)?/i,
    /(\d+)\s*(?:ghante|hours|hour)\s*(?:se|for)?/i,
  ];

  for (const pattern of durationPatterns) {
    const match = lower.match(pattern);
    if (match?.[1]) {
      const candidate = cleanText(match[1]).slice(0, 50);
      if (candidate) {
        state.duration = candidate;
        break;
      }
    }
  }

  if (!state.duration) {
    if (/\bsince yesterday\b/i.test(lower)) {
      state.duration = "since yesterday";
    } else if (/\bsince today\b/i.test(lower)) {
      state.duration = "since today";
    } else if (/\baaj se\b/i.test(lower)) {
      state.duration = "since today";
    } else if (/\bkal se\b/i.test(lower)) {
      state.duration = "since yesterday";
    }
  }

  /* TEMPERATURE */
  const tempPatterns = [
    /(?:fever|temperature|bukhar)[^\d]{0,20}(\d{2,3}(?:\.\d+)?)\s*(?:°?\s*f)?/i,
    /(\d{2,3}(?:\.\d+)?)\s*(?:degree|degrees|°)\s*(?:f|fahrenheit)?/i,
  ];

  for (const pattern of tempPatterns) {
    const match = lower.match(pattern);
    if (match?.[1]) {
      const temperature = Number(match[1]);
      if (temperature >= 90 && temperature <= 115) {
        state.temperature = `${match[1]}°F`;
        break;
      }
    }
  }

  /* SEVERITY */
  if (
    /\b(severe|very bad|very severe|bahut zyada|bahut tez|intense|extreme|tez)\b/i.test(
      text
    )
  ) {
    state.severity = "Severe";
  } else if (
    /\b(moderate|medium|manageable|thoda zyada)\b/i.test(text)
  ) {
    state.severity = "Moderate";
  } else if (/\b(mild|slight|thoda|kam)\b/i.test(text)) {
    state.severity = "Mild";
  }

  /* MEDICATIONS */
  const medicineMatch = lower.match(
    /(?:took|taking|taken|li|liye|leti|leta|dawai|medicine|tablet)\s+([a-zA-Z][a-zA-Z0-9-]{2,30})/i
  );

  if (
    medicineMatch?.[1] &&
    !state.medicationsTried.includes(medicineMatch[1])
  ) {
    state.medicationsTried.push(medicineMatch[1]);
  }


  if (isNegativeAnswer(text)) {
    state.associatedSymptoms = uniqueStrings([
      ...state.associatedSymptoms,
      "None reported",
    ]);
  }


  if (
    /\b(severe chest pain|crushing chest pain|can't breathe|cannot breathe|not able to breathe|unconscious|fainted|fainting|severe difficulty breathing|blood vomiting|vomiting blood|heavy bleeding)\b/i.test(
      lower
    )
  ) {
    state.emergencyWarning = true;
  }

  return normalizeHealthState(state);
}



function getAnsweredFields(state) {
  const s = normalizeHealthState(state);

  return {
    name: Boolean(s.name),
    mainConcern: Boolean(s.mainConcern),
    symptoms: s.symptoms.length > 0,
    duration: Boolean(s.duration),
    temperature: Boolean(s.temperature),
    severity: s.severity !== "Not assessed",
    associatedSymptoms:
      s.associatedSymptoms.length > 0 ||
      /no other symptoms/i.test(s.additionalNotes),
    medications: s.medicationsTried.length > 0,
  };
}



function getLastAssistantMessage(conversation = []) {
  return (
    normalizeConversation(conversation)
      .filter((x) => x.role === "assistant")
      .pop()?.content || ""
  );
}



function detectQuestionType(text = "") {
  const lower = cleanText(text).toLowerCase();

  if (/\b(name|naam)\b/i.test(lower)) {
    return "name";
  }

  if (
    /\b(main concern|main problem|health concern|problem|concern|symptom)\b/i.test(
      lower
    )
  ) {
    return "mainConcern";
  }

  if (
    /\b(how long|how many days|since when|duration|kab se|kitne din)\b/i.test(
      lower
    )
  ) {
    return "duration";
  }

  if (
    /\b(severity|how severe|how bad|mild|moderate|severe|kitna tez)\b/i.test(
      lower
    )
  ) {
    return "severity";
  }

  if (
    /\b(other symptoms|associated symptoms|anything else|anything more|aur koi|aur kya|aur symptoms)\b/i.test(
      lower
    )
  ) {
    return "associatedSymptoms";
  }

  if (/\b(medicine|medication|dawai|tablet)\b/i.test(lower)) {
    return "medications";
  }

  if (/\b(temperature|fever|degree|bukhar)\b/i.test(lower)) {
    return "temperature";
  }

  return "unknown";
}



function questionAlreadyAnswered(questionType, state) {
  const answered = getAnsweredFields(state);
  return Boolean(answered[questionType]);
}



function buildDeterministicResponse(
  state,
  latestUserText,
  language = "English",
  conversation = []
) {
  const s = normalizeHealthState(state);
  const isHindi = language === "Hindi";
  const answered = getAnsweredFields(s);

  if (!answered.name) {
    return {
      aiText: isHindi ? "Aapka naam kya hai?" : "May I know your name?",
      questionType: "name",
    };
  }

  if (!answered.mainConcern) {
    return {
      aiText: isHindi
        ? "Aapki main health problem ya symptom kya hai?"
        : "What is your main health concern or symptom?",
      questionType: "mainConcern",
    };
  }

  if (!answered.duration) {
    return {
      aiText: isHindi
        ? "Ye problem aapko kab se ho rahi hai?"
        : "How long have you been experiencing this?",
      questionType: "duration",
    };
  }

  const hasFever =
    s.symptoms.includes("Fever") || /fever|bukhar/i.test(s.mainConcern);

  if (hasFever && !answered.temperature) {
    return {
      aiText: isHindi
        ? "Kya aapne temperature check kiya hai? Agar haan, kitna tha?"
        : "Have you checked your temperature? If yes, what was it?",
      questionType: "temperature",
    };
  }

  if (!answered.severity) {
    return {
      aiText: isHindi
        ? "Aapke symptoms kitne severe hain?"
        : "How severe are your symptoms?",
      questionType: "severity",
    };
  }

  if (!answered.associatedSymptoms) {
    if (isNegativeAnswer(latestUserText)) {
      return {
        aiText: isHindi
          ? "Theek hai. Kya aapne iske liye koi dawa ya medicine li hai?"
          : "Okay. Have you taken any medicine for these symptoms?",
        questionType: "medications",
      };
    }

    return {
      aiText: isHindi
        ? "Kya iske saath koi aur symptoms bhi ho rahe hain?"
        : "Are you experiencing any other symptoms?",
      questionType: "associatedSymptoms",
    };
  }

  if (!answered.medications) {
    return {
      aiText: isHindi
        ? "Kya aapne iske liye koi medicine li hai?"
        : "Have you taken any medicine for these symptoms?",
      questionType: "medications",
    };
  }

  return {
    aiText: isHindi
      ? "Dhanyavaad. Maine aapki zaroori information note kar li hai."
      : "Thank you. I have noted the information you provided.",
    questionType: "complete",
  };
}



async function generateAIResponse(
  conversation = [],
  preferredLanguage = "auto",
  currentHealthState = EMPTY_HEALTH_STATE
) {
  if (!gemini) {
    throw new Error("GEMINI_API_KEY is missing in backend .env");
  }

  const normalizedConversation = normalizeConversation(conversation);

  const latestUserText =
    normalizedConversation.filter((item) => item.role === "user").pop()
      ?.content || "";

  const detectedLanguage = detectLanguage(latestUserText);

  const responseLanguage =
    preferredLanguage && preferredLanguage !== "auto"
      ? preferredLanguage
      : detectedLanguage;

  const healthState = normalizeHealthState(currentHealthState);

  if (isGeminiQuotaExhausted()) {
    const fallback = buildDeterministicResponse(
      healthState,
      latestUserText,
      detectedLanguage,
      normalizedConversation
    );

    return {
      aiText: fallback.aiText,
      detectedLanguage,
      questionType: fallback.questionType,
      extractedState: updateHealthStateFromText(healthState, latestUserText),
      quotaFallback: true,
    };
  }

  const history = normalizedConversation
    .map(
      (item) =>
        `${item.role === "assistant" ? "Assistant" : "User"}: ${
          item.content
        }`
    )
    .join("\n");

  const answered = getAnsweredFields(healthState);

  const lastAssistant = getLastAssistantMessage(normalizedConversation);

  const lastQuestionType = detectQuestionType(lastAssistant);

  const languageInstruction =
    responseLanguage === "Hindi"
      ? `
Reply in natural Hindi/Hinglish.
If the user uses Roman Hindi, you may also use Roman Hindi.
`
      : `
Reply in natural English.
Do not translate an English user message into Hindi.
`;

  const systemInstruction = `
You are an AI Health Screening Assistant.

You are NOT a doctor.
Do NOT diagnose.
Do NOT invent medical information.

Your task is to conduct a short adaptive health screening conversation.

IMPORTANT CONVERSATION RULES:

1. Ask EXACTLY ONE question at a time.
2. NEVER repeat a question that has already been answered.
3. The state below is persistent memory. Treat it as authoritative.
4. If a field already contains information, DO NOT ask that field again.
5. If the user says "bas yahi hai", "aur kuch nahi", "nothing else", "no other symptoms", treat associated symptoms as answered.
6. If the user gives multiple pieces of information in one message, remember ALL of them.
7. Never discard old information.
8. If the user says their name, preserve the name exactly.
9. If the user says a symptom, do not ask them for the main concern again.
10. If fever is already known, do not ask whether they have fever.
11. If duration is already known, do not ask duration again.
12. If temperature is already known, do not ask temperature again.
13. If severity is already known, do not ask severity again.
14. If associated symptoms have been answered, do not ask about other symptoms again.
15. After one field is answered, move to the NEXT useful field.
16. If all important fields are collected, stop asking repetitive questions and acknowledge completion.
17. Keep the response short because it will be spoken using TTS.
18. Maximum 25 words.
19. No markdown.
20. No emojis.
21. Do not output: "Here is the JSON" / "Here is the JSON requested" / "Assistant:" / "AI:" / "Response:"
22. Return ONLY JSON.
23. ${languageInstruction}

CURRENT HEALTH STATE:
${JSON.stringify(healthState, null, 2)}

ANSWERED FIELDS:
${JSON.stringify(answered, null, 2)}

LAST ASSISTANT QUESTION:
${lastAssistant || "None"}

LAST ASSISTANT QUESTION TYPE:
${lastQuestionType}

CONVERSATION:
${history}

Return exactly:

{
  "aiText": "one short response",
  "detectedLanguage": "English or Hindi",
  "questionType": "name | mainConcern | duration | temperature | severity | associatedSymptoms | medications | complete",
  "extractedState": {
    "name": "",
    "mainConcern": "",
    "symptoms": [],
    "duration": "",
    "temperature": "",
    "severity": "Not assessed",
    "associatedSymptoms": [],
    "medicationsTried": [],
    "additionalNotes": "",
    "emergencyWarning": false
  }
}
`;

  const GEMINI_TIMEOUT_MS = Number(process.env.GEMINI_TIMEOUT_MS || 8000);

  const abortController = new AbortController();

  const timeoutHandle = setTimeout(() => {
    abortController.abort();
  }, GEMINI_TIMEOUT_MS);

  try {
    console.log("\n========== GEMINI REQUEST ==========");

    const response = await gemini.models.generateContent({
      model: GEMINI_MODEL,

      contents:
        "Generate the next adaptive response to the latest user message.",

      config: {
        systemInstruction,
        maxOutputTokens: 1024,
        responseMimeType: "application/json",
      },

      signal: abortController.signal,
    });

    clearTimeout(timeoutHandle);

    const raw = String(response?.text || "").trim();

    console.log("\n========== GEMINI RAW ==========");
    console.log(raw);
    console.log("================================");

    if (!raw) {
      throw new Error("Gemini returned an empty response.");
    }

    const parsed = safeParseJSON(raw);

    if (!parsed) {
      console.warn(
        "⚠️ Gemini JSON invalid. Using deterministic state-aware fallback."
      );

      const fallback = buildDeterministicResponse(
        healthState,
        latestUserText,
        detectedLanguage,
        normalizedConversation
      );

      return {
        aiText: fallback.aiText,
        detectedLanguage,
        questionType: fallback.questionType,
        extractedState: updateHealthStateFromText(
          healthState,
          latestUserText
        ),
      };
    }

    let aiText = cleanText(
      parsed.aiText || parsed.response || parsed.message || ""
    );

    aiText = aiText.replace(/^(AI|Assistant|Response)\s*:\s*/i, "").trim();

    if (!aiText) {
      const fallback = buildDeterministicResponse(
        healthState,
        latestUserText,
        detectedLanguage,
        normalizedConversation
      );

      aiText = fallback.aiText;
    }

    let extractedState = mergeHealthState(
      healthState,
      parsed.extractedState || {}
    );

    extractedState = updateHealthStateFromText(extractedState, latestUserText);

    let questionType = parsed.questionType || detectQuestionType(aiText);

    if (
      questionType !== "complete" &&
      questionAlreadyAnswered(questionType, extractedState)
    ) {
      console.warn(`⚠️ Gemini attempted repeated question: ${questionType}`);

      const deterministic = buildDeterministicResponse(
        extractedState,
        latestUserText,
        detectedLanguage,
        normalizedConversation
      );

      aiText = deterministic.aiText;
      questionType = deterministic.questionType;
    }

    const previousAssistant = getLastAssistantMessage(normalizedConversation);

    if (
      previousAssistant &&
      cleanText(previousAssistant).toLowerCase() ===
        cleanText(aiText).toLowerCase()
    ) {
      console.warn(" Duplicate AI question detected. Moving to next question.");

      const deterministic = buildDeterministicResponse(
        extractedState,
        latestUserText,
        detectedLanguage,
        normalizedConversation
      );

      if (
        cleanText(deterministic.aiText).toLowerCase() ===
        cleanText(previousAssistant).toLowerCase()
      ) {
        aiText =
          detectedLanguage === "Hindi"
            ? "Theek hai. Maine ye information note kar li hai."
            : "Okay. I have noted that information.";

        questionType = "complete";
      } else {
        aiText = deterministic.aiText;
        questionType = deterministic.questionType;
      }
    }

    return {
      aiText,
      detectedLanguage,
      questionType,
      extractedState,
    };
  } catch (error) {
    clearTimeout(timeoutHandle);

    console.error("❌ Gemini error:", error);

    const message = String(error?.message || "");

    if (error?.name === "AbortError" || /aborted|abort/i.test(message)) {
      console.warn(
        `⚠️ Gemini timed out after ${GEMINI_TIMEOUT_MS}ms. Using deterministic fallback.`
      );

      const fallback = buildDeterministicResponse(
        healthState,
        latestUserText,
        detectedLanguage,
        normalizedConversation
      );

      return {
        aiText: fallback.aiText,
        detectedLanguage,
        questionType: fallback.questionType,
        extractedState: updateHealthStateFromText(
          healthState,
          latestUserText
        ),
        timeoutFallback: true,
      };
    }

    if (
      error?.status === 429 ||
      error?.code === 429 ||
      /quota|resource exhausted|rate.?limit/i.test(message)
    ) {
    
      const retryMatch = message.match(/retryDelay["\s:]+(\d+)s/i);
      const retrySeconds = retryMatch ? Number(retryMatch[1]) : null;

      markGeminiQuotaExhausted(
        retrySeconds && retrySeconds > 600 ? retrySeconds : 600
      );

      const fallback = buildDeterministicResponse(
        healthState,
        latestUserText,
        detectedLanguage,
        normalizedConversation
      );

      return {
        aiText: fallback.aiText,
        detectedLanguage,
        questionType: fallback.questionType,
        extractedState: updateHealthStateFromText(
          healthState,
          latestUserText
        ),
        quotaFallback: true,
      };
    }

    if (
      error?.status === 404 ||
      /model.*not found|not found.*model|no longer available/i.test(message)
    ) {
      throw new Error(
        `Gemini model "${GEMINI_MODEL}" is unavailable. Set GEMINI_MODEL to a model available for your API key.`
      );
    }

    if (error?.status === 500 || /internal error/i.test(message)) {
      console.warn(
        "⚠️ Gemini internal error. Continuing with deterministic conversation."
      );

      const fallback = buildDeterministicResponse(
        healthState,
        latestUserText,
        detectedLanguage,
        normalizedConversation
      );

      return {
        aiText: fallback.aiText,
        detectedLanguage,
        questionType: fallback.questionType,
        extractedState: updateHealthStateFromText(
          healthState,
          latestUserText
        ),
        deterministicFallback: true,
      };
    }

    throw error;
  }
}



async function generateSarvamSpeech(text, language = "English") {
  if (!SARVAM_API_KEY) {
    throw new Error("SARVAM_API_KEY is missing in backend .env");
  }

  const clean = cleanText(text);

  if (!clean) {
    throw new Error("TTS text is empty");
  }

  const normalized = String(language).toLowerCase();

  const targetLanguage = normalized.includes("hi") ? "hi-IN" : "en-IN";

  const speaker =
    targetLanguage === "hi-IN" ? SARVAM_HI_SPEAKER : SARVAM_EN_SPEAKER;

  console.log(`🔊 Sarvam TTS: ${targetLanguage} ${speaker}`);

  const response = await fetch("https://api.sarvam.ai/text-to-speech", {
    method: "POST",

    headers: {
      "Content-Type": "application/json",
      "Api-Subscription-Key": SARVAM_API_KEY,
    },

    body: JSON.stringify({
      inputs: [clean.slice(0, 2500)],
      target_language_code: targetLanguage,
      speaker,
      pace: 1,
      speech_sample_rate: 24000,
      model: SARVAM_TTS_MODEL,
    }),
  });

  if (!response.ok) {
    const body = await response.text();
    throw new Error(`Sarvam TTS ${response.status}: ${body}`);
  }

  const result = await response.json();

  const audioBase64 = result?.audios?.[0];

  if (!audioBase64) {
    throw new Error("Sarvam did not return audio.");
  }

  return Buffer.from(audioBase64, "base64");
}



function normalizeMimeType(mimeType = "audio/webm") {
  const base = String(mimeType).split(";")[0].trim().toLowerCase();

  const allowed = new Set([
    "audio/mpeg","audio/mp3","audio/wav","audio/x-wav","audio/wave",
    "audio/aac","audio/aiff","audio/ogg","audio/opus","audio/flac",
    "audio/mp4","audio/x-m4a","audio/amr","audio/webm","video/webm",
  ]);

  return allowed.has(base) ? base : "audio/webm";
}




async function transcribeSarvamAudio(audioBase64, mimeType = "audio/webm") {
  if (!SARVAM_API_KEY) {
    throw new Error("SARVAM_API_KEY is missing in backend .env");
  }

  if (!audioBase64) {
    throw new Error("audioBase64 is required");
  }

  let base64 = String(audioBase64);

  if (base64.includes(",")) {
    base64 = base64.split(",").pop();
  }

  const buffer = Buffer.from(base64, "base64");

  if (!buffer.length) {
    throw new Error("Invalid audio data.");
  }

  const cleanMimeType = normalizeMimeType(mimeType);

  const form = new FormData();

  const extension = getAudioExtension(cleanMimeType);

  const blob = new Blob([buffer], { type: cleanMimeType });

  form.append("file", blob, `speech.${extension}`);

  form.append("model", SARVAM_STT_MODEL);
  form.append("mode", "transcribe");
  form.append("language_code", "unknown");

  console.log(`🎙️ Sarvam STT: ${cleanMimeType} ${buffer.length} bytes`);

  const response = await fetch("https://api.sarvam.ai/speech-to-text", {
    method: "POST",

    headers: {
      "api-subscription-key": SARVAM_API_KEY,
    },

    body: form,
  });

  if (!response.ok) {
    const body = await response.text();
    throw new Error(`Sarvam STT ${response.status}: ${body}`);
  }

  const result = await response.json();

  const transcript = cleanText(result?.transcript || "");

  const languageCode = result?.language_code || "";

  return {
    text: transcript,
    languageCode,
    confidence: result?.language_probability ?? null,
    requestId: result?.request_id || null,
  };
}




function getAudioExtension(mimeType = "") {
  const value = String(mimeType).toLowerCase();

  if (value.includes("wav")) {
    return "wav";
  }

  if (value.includes("mpeg") || value.includes("mp3")) {
    return "mp3";
  }

  if (value.includes("ogg")) {
    return "ogg";
  }

  if (value.includes("opus")) {
    return "opus";
  }

  if (value.includes("mp4")) {
    return "mp4";
  }

  if (value.includes("m4a")) {
    return "m4a";
  }

  return "webm";
}



app.get("/health", (req, res) => {
  res.json({
    status: "ok",
    server: "AI Health Screening Backend",
    geminiConfigured: Boolean(GEMINI_API_KEY),
    sarvamConfigured: Boolean(SARVAM_API_KEY),
    model: GEMINI_MODEL,
    sarvamSTT: SARVAM_STT_MODEL,
    sarvamTTS: SARVAM_TTS_MODEL,
    websocket: `ws://localhost:${PORT}/ws`,
    geminiQuotaExhausted: isGeminiQuotaExhausted(),
  });
});



app.post("/api/triage/respond", async (req, res) => {
  try {
    const {
      conversationHistory = [],
      currentHealthState = EMPTY_HEALTH_STATE,
      userText = "",
      preferredLanguage = "auto",
    } = req.body || {};

    const text = cleanText(userText);

    if (!text) {
      return res.status(400).json({
        success: false,
        error: "userText is required",
      });
    }

    let conversation = normalizeConversation(conversationHistory);

    const last = conversation[conversation.length - 1];

    if (
      !(
        last?.role === "user" &&
        cleanText(last.content).toLowerCase() === text.toLowerCase()
      )
    ) {
      conversation.push({
        role: "user",
        content: text,
      });
    }

    let state = updateHealthStateFromText(currentHealthState, text);

    const language = detectLanguage(text);

    const result = await generateAIResponse(
      conversation,
      preferredLanguage === "auto" ? language : preferredLanguage,
      state
    );

    state = mergeHealthState(state, result.extractedState);

    res.json({
      success: true,
      aiText: result.aiText,
      detectedLanguage: result.detectedLanguage,
      questionType: result.questionType,
      extractedState: state,
      aiDegraded: Boolean(
        result.quotaFallback ||
          result.timeoutFallback ||
          result.deterministicFallback
      ),
      degradeReason: result.quotaFallback
        ? "rate_limit"
        : result.timeoutFallback
        ? "timeout"
        : result.deterministicFallback
        ? "server_error"
        : null,
    });
  } catch (error) {
    console.error("/api/triage/respond:", error);

    const message = String(error?.message || "");

    const status = /quota|rate.?limit|resource exhausted/i.test(message)
      ? 429
      : 500;

    res.status(status).json({
      success: false,
      error: message || "AI response failed",
    });
  }
});



app.post("/api/triage/stt", async (req, res) => {
  try {
    const { audioBase64, mimeType = "audio/webm" } = req.body || {};

    if (!audioBase64) {
      return res.status(400).json({
        success: false,
        error: "audioBase64 is required",
      });
    }

    const result = await transcribeSarvamAudio(audioBase64, mimeType);

    res.json({
      success: true,
      text: result.text,
      languageCode: result.languageCode,
      confidence: result.confidence,
      requestId: result.requestId,
    });
  } catch (error) {
    console.error("❌ /api/triage/stt:", error);

    res.status(500).json({
      success: false,
      text: "",
      error: error?.message || "Speech recognition failed.",
    });
  }
});


app.post("/api/triage/tts", async (req, res) => {
  try {
    const { text, language = "English" } = req.body || {};

    if (!text?.trim()) {
      return res.status(400).json({
        success: false,
        error: "text is required",
      });
    }

    const audio = await generateSarvamSpeech(text, language);

    res.setHeader("Content-Type", "audio/wav");
    res.setHeader("Content-Length", audio.length);
    res.setHeader("Cache-Control", "no-store");

    res.send(audio);
  } catch (error) {
    console.error("/api/triage/tts:", error);

    res.status(500).json({
      success: false,
      error: error?.message || "TTS failed",
    });
  }
});


async function generateHealthReport(conversation = [], healthState = {}) {
  const state = normalizeHealthState(healthState);

  const normalizedConversation = normalizeConversation(conversation);

  const deterministicReport = {
    patientName: state.name || "Not provided",

    summary: buildSummary(state),

    mainConcern: state.mainConcern || "Not provided",

    symptoms: state.symptoms.length ? state.symptoms : ["Not provided"],

    associatedSymptoms: state.associatedSymptoms.length
      ? state.associatedSymptoms
      : /no other symptoms/i.test(state.additionalNotes)
      ? ["No other symptoms reported"]
      : ["Not provided"],

    duration: state.duration || "Not provided",

    temperature: state.temperature || "Not provided",

    severity: state.severity || "Not assessed",

    medicationsTried: state.medicationsTried.length
      ? state.medicationsTried
      : ["Not provided"],

    concerns: state.emergencyWarning
      ? [
          "Emergency warning signs were reported. Immediate professional medical evaluation is recommended.",
        ]
      : [],

    followUp: state.emergencyWarning
      ? "Seek immediate professional/emergency medical attention."
      : "Follow up with a healthcare professional if symptoms persist, worsen, or new concerning symptoms develop.",
  };

  if (!gemini || isGeminiQuotaExhausted()) {
    return deterministicReport;
  }

  const history = normalizedConversation
    .map(
      (item) =>
        `${item.role === "assistant" ? "Assistant" : "User"}: ${
          item.content
        }`
    )
    .join("\n");

  const prompt = `
You are summarizing a basic health screening conversation.

Do NOT diagnose.
Do NOT invent information.
Use ONLY information explicitly provided by the user.

Known state:
${JSON.stringify(state, null, 2)}

Conversation:
${history || "No conversation recorded."}

Create a concise clinical-style screening summary.

Return ONLY JSON:

{
  "patientName": "",
  "summary": "",
  "mainConcern": "",
  "symptoms": [],
  "associatedSymptoms": [],
  "duration": "",
  "temperature": "",
  "severity": "",
  "medicationsTried": [],
  "concerns": [],
  "followUp": ""
}

Rules:
- Mention what the patient is experiencing.
- Mention duration if known.
- Mention temperature if known.
- Mention severity if known.
- Mention associated symptoms.
- Mention medications if discussed.
- Do not diagnose.
- Do not invent.
- If information was not provided use "Not provided".
- Arrays must contain strings.
- Keep summary readable for a doctor.
- Write "summary" as 3-5 flowing, natural clinical sentences forming one coherent paragraph, NOT short fragments joined by periods.
- Do NOT repeat the same symptom/fact in two different sentences of the summary (e.g. if mainConcern is "Fever", don't also list "Fever" again separately in the symptoms sentence).
- Start the summary with the patient's name (or "The patient" if name unknown), then their main concern with duration, then vitals/severity, then associated symptoms, then medications tried — as one natural paragraph, not a checklist.
`;

  try {
    const response = await gemini.models.generateContent({
      model: GEMINI_MODEL,
      contents: prompt,
      config: {
        maxOutputTokens: 700,
        responseMimeType: "application/json",
      },
    });

    const raw = String(response?.text || "").trim();

    const parsed = safeParseJSON(raw);

    if (!parsed) {
      return deterministicReport;
    }

    return {
      patientName: parsed.patientName || deterministicReport.patientName,

      summary: parsed.summary || deterministicReport.summary,

      mainConcern: parsed.mainConcern || deterministicReport.mainConcern,

      symptoms: Array.isArray(parsed.symptoms)
        ? parsed.symptoms
        : deterministicReport.symptoms,

      associatedSymptoms: Array.isArray(parsed.associatedSymptoms)
        ? parsed.associatedSymptoms
        : deterministicReport.associatedSymptoms,

      duration: parsed.duration || deterministicReport.duration,

      temperature: parsed.temperature || deterministicReport.temperature,

      severity: parsed.severity || deterministicReport.severity,

      medicationsTried: Array.isArray(parsed.medicationsTried)
        ? parsed.medicationsTried
        : deterministicReport.medicationsTried,

      concerns: Array.isArray(parsed.concerns)
        ? parsed.concerns
        : deterministicReport.concerns,

      followUp: parsed.followUp || deterministicReport.followUp,
    };
  } catch (error) {
    console.error("Report Gemini error:", error?.message);

    const message = String(error?.message || "");

    if (
      error?.status === 429 ||
      error?.code === 429 ||
      /quota|resource exhausted|rate.?limit/i.test(message)
    ) {
      const retryMatch = message.match(/retryDelay["\s:]+(\d+)s/i);
      const retrySeconds = retryMatch ? Number(retryMatch[1]) : null;

      markGeminiQuotaExhausted(
        retrySeconds && retrySeconds > 600 ? retrySeconds : 600
      );
    }

    return deterministicReport;
  }
}




function buildSummary(state) {
  const s = normalizeHealthState(state);
  const sentences = [];


  const subject = s.name ? s.name : "The patient";
  let opening = `${subject} presented with ${
    s.mainConcern ? s.mainConcern.toLowerCase() : "a health concern"
  }`;

  if (s.duration) {
    opening += ` for the past ${s.duration}`;
  }

  opening += ".";
  sentences.push(opening);

  const mainConcernLower = (s.mainConcern || "").toLowerCase();
  const extraSymptoms = s.symptoms.filter(
    (sym) => sym.toLowerCase() !== mainConcernLower
  );

  if (extraSymptoms.length) {
    sentences.push(
      `Additional symptoms noted include ${extraSymptoms
        .join(", ")
        .toLowerCase()}.`
    );
  }

  if (s.temperature) {
    sentences.push(`Recorded temperature was ${s.temperature}.`);
  }

  if (s.severity && s.severity !== "Not assessed") {
    sentences.push(
      `Overall severity was assessed as ${s.severity.toLowerCase()}.`
    );
  }

  const filteredAssociated = s.associatedSymptoms.filter(
    (x) => x !== "None reported"
  );

  if (filteredAssociated.length) {
    sentences.push(
      `Associated symptoms reported include ${filteredAssociated
        .join(", ")
        .toLowerCase()}.`
    );
  } else if (s.associatedSymptoms.includes("None reported")) {
    sentences.push("No other associated symptoms were reported.");
  }

  if (s.medicationsTried.length) {
    sentences.push(
      `The patient has tried the following medication(s): ${s.medicationsTried.join(
        ", "
      )}.`
    );
  }

  if (s.emergencyWarning) {
    sentences.push(
      "Warning signs suggestive of a possible medical emergency were reported during this screening."
    );
  }

  if (!sentences.length) {
    return "Limited information was provided during the screening call.";
  }

  return sentences.join(" ");
}


app.post("/api/report/generate", async (req, res) => {
  try {
    const body = req.body || {};

    const conversation =
      body.conversationHistory || body.conversation || [];

    const state = body.healthState || body.currentHealthState || EMPTY_HEALTH_STATE;

    const report = await generateHealthReport(conversation, state);

    res.json({
      success: true,
      report,
    });
  } catch (error) {
    console.error("/api/report/generate:", error);

    res.status(500).json({
      success: false,
      error: error?.message || "Report generation failed",
    });
  }
});



app.use((req, res) => {
  res.status(404).json({
    success: false,
    error: `Route ${req.method} ${req.originalUrl} not found`,
  });
});



const server = http.createServer(app);



const wss = new WebSocket.Server({
  server,
  path: "/ws",
});


wss.on("connection", (socket) => {
  console.log("🔌 Frontend WebSocket connected");

  let conversation = [];

  let healthState = {
    ...EMPTY_HEALTH_STATE,
  };

  let preferredLanguage = "auto";

  let processing = Promise.resolve();

  let callActive = false;

  sendJSON(socket, {
    type: "connected",
    message: "WebSocket connected",
  });

  async function processMessage(message) {
    console.log(`📩 WS: ${message.type}`);

    /* PING */
    if (message.type === "ping") {
      sendJSON(socket, { type: "pong" });
      return;
    }

    /* START CALL */
    if (message.type === "start_call") {
      conversation = [];

      healthState = {
        ...EMPTY_HEALTH_STATE,
      };

      preferredLanguage = message.preferredLanguage || "auto";

      callActive = true;

      sendJSON(socket, { type: "call_started" });

      return;
    }

    /* END CALL */
    if (message.type === "end_call") {
      callActive = false;

      sendJSON(socket, {
        type: "call_ended",
        state: healthState,
      });

      return;
    }

    /* USER TEXT */
    if (message.type === "user_text") {
      if (!callActive) {
        callActive = true;
      }

      const text = cleanText(message.text || "");

      if (!text) {
        sendJSON(socket, { type: "empty_transcript" });
        return;
      }

      console.log(`📩 USER: ${text}`);

      const lastMessage = conversation[conversation.length - 1];

      if (
        lastMessage?.role === "user" &&
        cleanText(lastMessage.content).toLowerCase() === text.toLowerCase()
      ) {
        console.warn("⚠️ Duplicate user message ignored.");
        return;
      }

      const language = detectLanguage(text);

      conversation.push({
        role: "user",
        content: text,
      });

      healthState = updateHealthStateFromText(healthState, text);

      sendJSON(socket, {
        type: "transcript",
        text,
        language,
      });

      sendJSON(socket, {
        type: "language_detected",
        language,
      });

      sendJSON(socket, {
        type: "state_update",
        state: healthState,
      });

      /* GEMINI */
      let result;

      try {
        result = await generateAIResponse(
          conversation,
          message.preferredLanguage || preferredLanguage || language,
          healthState
        );
      } catch (error) {
        console.error(" Gemini error:", error);

        const fallback = buildDeterministicResponse(
          healthState,
          text,
          language,
          conversation
        );

        result = {
          aiText: fallback.aiText,
          detectedLanguage: language,
          questionType: fallback.questionType,
          extractedState: updateHealthStateFromText(healthState, text),
          deterministicFallback: true,
        };
      }


      if (
        result.quotaFallback ||
        result.timeoutFallback ||
        result.deterministicFallback
      ) {
        sendJSON(socket, {
          type: "ai_degraded",
          reason: result.quotaFallback
            ? "rate_limit"
            : result.timeoutFallback
            ? "timeout"
            : "server_error",
          message:
            language === "Hindi"
              ? "AI thoda slow chal raha hai, basic mode use ho raha hai."
              : "AI is temporarily rate-limited — using basic guided mode.",
        });
      }

      healthState = mergeHealthState(healthState, result.extractedState);

      conversation.push({
        role: "assistant",
        content: result.aiText,
      });

      sendJSON(socket, {
        type: "state_update",
        state: healthState,
      });

      sendJSON(socket, {
        type: "assistant_text",
        text: result.aiText,
        language: result.detectedLanguage,
        questionType: result.questionType,
      });

      console.log(`🤖 AI: ${result.aiText}`);

      sendJSON(socket, {
        type: "turn_complete",
        state: healthState,
      });
    }
  }

  socket.on("message", (raw, isBinary) => {
    if (isBinary) {
      return;
    }

    let message;

    try {
      message = JSON.parse(raw.toString());
    } catch (error) {
      console.error(" Invalid WS JSON:", error);

      sendJSON(socket, {
        type: "error",
        message: "Invalid WebSocket message.",
      });

      return;
    }

    processing = processing
      .then(() => processMessage(message))
      .catch((error) => {
        console.error(" WebSocket message error:", error);

        sendJSON(socket, {
          type: "error",
          message: error?.message || "WebSocket request failed",
        });
      });
  });

  socket.on("close", () => {
    callActive = false;
    console.log("🔌 Frontend WebSocket disconnected");
  });

  socket.on("error", (error) => {
    console.error(" WebSocket error:", error);
  });
});



async function logAvailableGeminiModels() {
  if (!gemini) {
    return;
  }

  try {
    const models = await gemini.models.list();

    const names = [];

    for await (const model of models) {
      const name = String(model?.name || "");

      if (/gemini/i.test(name)) {
        names.push(name);
      }
    }

    console.log("\nAvailable Gemini models:");

    console.log(names.slice(0, 50).join("\n") || "No Gemini models returned");

    console.log("================================");
  } catch (error) {
    console.warn("Could not list Gemini models:", error?.message);
  }
}



server.listen(PORT, "0.0.0.0", async () => {
  console.log("========================================");
  console.log(` Server running: http://localhost:${PORT}`);
  console.log(` WebSocket: ws://localhost:${PORT}/ws`);
  console.log(` Health: http://localhost:${PORT}/health`);
  // console.log(` Gemini: ${GEMINI_API_KEY ? "Configured" : "MISSING"}`);
  // console.log(` Sarvam: ${SARVAM_API_KEY ? "Configured" : "MISSING"}`);
  // console.log(` Gemini model: ${GEMINI_MODEL}`);
  // console.log(` Sarvam STT: ${SARVAM_STT_MODEL}`);
  // console.log(` Sarvam TTS: ${SARVAM_TTS_MODEL}`);
  // console.log("========================================");

  await logAvailableGeminiModels();
});



server.on("error", (error) => {
  console.error("❌ SERVER ERROR:", error);
});