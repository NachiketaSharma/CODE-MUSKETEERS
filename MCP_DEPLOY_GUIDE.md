# SignBridge AI — MCP Server: Local Run & Live Deploy Guide

This covers the **separate MCP server** module (`mcp_server/`), which is a
different thing from your Streamlit dashboard (`app.py`). The dashboard is
what judges *watch*; the MCP server is what judges' tools *connect to and
call directly* — that's what satisfies the "live, deployed MCP" rule.

---

## ⚠️ First: rotate your API key

You shared a live-looking API key earlier in this conversation. Treat it as
compromised — go to Google AI Studio (or Google Cloud Console) right now and
**generate a new key**, then use that new one below. Never paste real keys
into chat, code files, or anything that gets committed to GitHub.

---

## Part 1 — What You're Actually Deploying

`mcp_server/` is a small, independent Python web service. It exposes three
callable "tools" over the Model Context Protocol:

| Tool | What it does |
|---|---|
| `translate_signs` | Takes a gloss sequence like `"HELP CHEST PAIN"` → returns a clinical sentence + urgency suggestion (via Gemini) |
| `lookup_context_dictionary` | Takes one sign token → returns its plain-English meaning |
| `generate_speech_payload` | Takes a sentence → returns text/SSML ready for any text-to-speech engine |

Once deployed, it has its own public URL (like
`https://signbridge-mcp-server.onrender.com/mcp`) that any MCP client —
including the judges' testing tool — can point at and call these tools on.

---

## Part 2 — Run It Locally First (always test before deploying)

1. Open a terminal inside your project folder, then into the new subfolder:
   ```
   cd mcp_server
   ```

2. Create a virtual environment for this module (keeps it separate from your
   Streamlit app's environment):
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. Install what it needs:
   ```
   pip install -r requirements.txt
   ```

4. Copy the environment template and fill in your **new, rotated** key:
   ```
   copy .env.example .env
   ```
   Open `.env` in Notepad and paste your key after `GEMINI_API_KEY=`.

5. Run the server:
   ```
   python server.py
   ```
   You should see it start on `http://0.0.0.0:8000`.

6. **Test it responds** — open a new terminal tab and run:
   ```
   curl http://localhost:8000/mcp
   ```
   Any response (even an error about missing MCP headers) means the server
   is alive. For a proper interactive test, install the official MCP
   Inspector (`npx @modelcontextprotocol/inspector`) and point it at
   `http://localhost:8000/mcp` — it'll show you the three tools and let you
   call them by hand.

If `server.py` errors on startup about the `transport` argument, your
installed `fastmcp` version may use different naming. Open `.env` and
change `MCP_TRANSPORT` to `sse` or `streamable-http` and try again.

---

## Part 3 — Push It Live (Render — recommended, easiest)

1. Make sure `mcp_server/`, `render.yaml`, and everything in this guide are
   committed and pushed to your GitHub repo (`CODE-MUSKETEERS`).
   **Do not commit your `.env` file** — only `.env.example` should be in
   the repo. If you haven't already, create a `.gitignore` with a line
   that just says `.env`.

2. Go to **render.com**, sign in with GitHub.

3. Click **New +** → **Blueprint**. Point it at your repo — Render will
   automatically detect `render.yaml` and configure the service for you.

4. Before the first deploy finishes, go to the service's **Environment**
   tab and add your real key:
   - Key: `GEMINI_API_KEY`
   - Value: *(your new, rotated key)*

5. Click **Deploy**. Wait for the build to finish (a few minutes).

6. Your live MCP server URL will look like:
   ```
   https://signbridge-mcp-server.onrender.com/mcp
   ```
   **This is the URL you submit to the judges.**

7. Sanity-check it's really live:
   ```
   curl https://signbridge-mcp-server.onrender.com/mcp
   ```

**Free-tier heads-up:** Render's free web services "sleep" after 15 minutes
of no traffic and take ~30-60 seconds to wake up on the next request. If
you're demoing live, hit the URL once a minute or two before judges test it
so it's already awake.

---

## Part 4 — Alternative: Fly.io (if Render doesn't work for you)

1. Install the Fly CLI: https://fly.io/docs/hands-on/install-flyctl/
2. From inside `mcp_server/`:
   ```
   fly launch --no-deploy
   ```
   (it will detect the existing `fly.toml` and `Dockerfile`)
3. Set your secret (never in the toml file):
   ```
   fly secrets set GEMINI_API_KEY=your_new_key_here
   ```
4. Deploy:
   ```
   fly deploy
   ```
5. Your URL will be `https://signbridge-mcp-server.fly.dev/mcp`.

---

## Part 5 — What to Tell Judges

Short version to say out loud:
> "SignBridge AI has a live MCP server judges can connect to directly —
> it exposes three tools: translating a sign sequence into a clinical
> sentence with a triage urgency suggestion, looking up what a specific
> sign means, and preparing a speech-ready payload for text-to-speech.
> It's Gemini-powered on the backend and completely separate from our
> demo dashboard, so it can be tested independently."

If asked about the triage/urgency output, be upfront: **it's a decision-
support suggestion, never a diagnosis** — that's baked into the tool's own
description and every response it returns.
