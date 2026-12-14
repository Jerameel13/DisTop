Run and deploy your app
This app is already hosted and live on Render.

Architecture
The project has two parts, deployed as separate services on 
Render
:

Frontend — React + Vite + Tailwind. Talks to the backend through relative /api/... routes.
Backend — FastAPI (Python). Runs the ABSA sentiment model locally with Hugging Face transformers, so it needs no external AI API key.
URLs
Service	URL
Backend	
https://distop-backend.onrender.com
Frontend	
https://distop.onrender.com

Deploy on Render
Service- Backend	
Build Command	- pip install -r backend/requirements.txt 	
Start Command	- uvicorn backend.main:app --host 0.0.0.0 --port $PORT
Run Locally
Prerequisites: Node.js and Python 3.11+

Install frontend dependencies: npm install
Install backend dependencies: pip install -r backend/requirements.txt
Start the frontend: npm run dev
The backend loads its model from Hugging Face on first run, so the first startup takes longer than the ones after it.
