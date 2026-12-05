import express from 'express';
import OpenAI from 'openai';
import { randomUUID } from 'crypto';
import rateLimit from 'express-rate-limit';
import path from 'path';
import { fileURLToPath } from 'url';

const app = express();
app.set('trust proxy', 1); 
app.use(express.json());
app.use(express.static('public'));
app.use('/api/', rateLimit({ windowMs: 60 * 1000, limit: 10 })); 
const __dirname = path.dirname(fileURLToPath(import.meta.url));

app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

const client = new OpenAI({
  apiKey: process.env.GROQ_API_KEY,
  baseURL: 'https://api.groq.com/openai/v1',
  timeout: 60000,
  maxRetries: 2,
});

const MODEL = 'openai/gpt-oss-120b';

// ---------- tools ----------
function getWeatherDetails({ city }) {
  const data = {
    belgaum: '10°C, Partly Cloudy',
    bangalore: '25°C, Sunny',
    mumbai: '30°C, Humid',
  };
  return data[city.toLowerCase()] ?? 'Weather data not available for this city.';
}

function calculate({ a, b, operation }) {
  switch (operation) {
    case 'add': return String(a + b);
    case 'subtract': return String(a - b);
    case 'multiply': return String(a * b);
    case 'divide': return b === 0 ? 'Error: division by zero' : String(a / b);
    default: return 'Error: unknown operation';
  }
}

const toolFunctions = { getWeatherDetails, calculate };

const tools = [
  {
    type: 'function',
    function: {
      name: 'getWeatherDetails',
      description: 'Get the weather details for a given city.',
      parameters: {
        type: 'object',
        properties: { city: { type: 'string', description: 'The city name.' } },
        required: ['city'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'calculate',
      description: 'Do basic arithmetic on two numbers.',
      parameters: {
        type: 'object',
        properties: {
          a: { type: 'number' },
          b: { type: 'number' },
          operation: { type: 'string', enum: ['add', 'subtract', 'multiply', 'divide'] },
        },
        required: ['a', 'b', 'operation'],
      },
    },
  },
];

const SYSTEM_PROMPT = `You are a helpful assistant.
Use getWeatherDetails for weather questions and calculate for arithmetic.
If no tool is needed, answer directly. Reply in plain text without markdown.`;

// ---------- chat history per browser session ----------
app.post('/api/chat', async (req, res) => {
  const { history = [], message } = req.body ?? {};
  if (!message || !message.trim()) {
    return res.status(400).json({ error: 'Message is required.' });
  }
  if (message.length > 500) {
    return res.status(400).json({ error: 'Message too long (max 500 characters).' });
  }

  const past = (Array.isArray(history) ? history : [])
    .slice(-20)
    .filter(m => (m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string')
    .map(m => ({ role: m.role, content: m.content.slice(0, 1000) }));

  const messages = [
    { role: 'system', content: SYSTEM_PROMPT },
    ...past,
    { role: 'user', content: message },
  ];
  const toolLog = [];

  try {
    for (let step = 0; step < 5; step++) {
      const response = await client.chat.completions.create({ model: MODEL, messages, tools });
      const msg = response.choices[0].message;
      messages.push(msg);

      if (!msg.tool_calls || msg.tool_calls.length === 0) {
        return res.json({ reply: msg.content, tools: toolLog });
      }

      for (const call of msg.tool_calls) {
        let result;
        try {
          const fn = toolFunctions[call.function.name];
          result = fn ? fn(JSON.parse(call.function.arguments)) : `Error: unknown tool ${call.function.name}`;
        } catch (e) {
          result = `Error: ${e.message}`;
        }
        toolLog.push({ name: call.function.name, args: call.function.arguments, result: String(result) });
        messages.push({ role: 'tool', tool_call_id: call.id, content: String(result) });
      }
    }
    res.status(500).json({ error: 'Too many tool steps. Try rephrasing.' });
  } catch (err) {
    res.status(500).json({ error: `${err.status ?? ''} ${err.message}`.trim() });
  }
});

if (!process.env.VERCEL) {
  const PORT = process.env.PORT || 3000;
  app.listen(PORT, () => console.log(`Running on port ${PORT}`));
}

export default app;