# Tamil Nadu Real-Time Weather Dashboard

A simple Python FastAPI backend + HTML/CSS/JavaScript frontend that fetches
current and hourly weather data from Open-Meteo.

## Data source
Open-Meteo forecast API:
https://api.open-meteo.com/v1/forecast

No API key is required for non-commercial use.

## Update interval
The browser refreshes the weather data every 10 minutes (600 seconds).

Important: fetching every 10 minutes does NOT mean the provider creates a new
weather observation every 10 minutes. Open-Meteo combines weather models with
different update cycles. The application therefore describes this as
"near-real-time" weather.

## Run

Windows PowerShell:

```powershell
cd tamilnadu_weather_python
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

Then open:

http://127.0.0.1:8000

If PowerShell blocks activation, you can run:

```powershell
venv\Scripts\python.exe main.py
```

## API

Current selected city:

GET /api/weather/tiruppur

Other supported cities:

GET /api/weather/coimbatore
GET /api/weather/chennai
GET /api/weather/madurai
GET /api/weather/salem
GET /api/weather/erode
GET /api/weather/trichy
GET /api/weather/tirunelveli
GET /api/weather/thoothukudi
GET /api/weather/vellore

List cities:

GET /api/cities

Health check:

GET /api/health

## Architecture

Browser -> FastAPI backend -> Open-Meteo API

The backend keeps the external API key/data-source logic separate from the
frontend and adds a simple 5-minute server-side cache to avoid unnecessary
external requests. The frontend polls the backend every 10 minutes.
