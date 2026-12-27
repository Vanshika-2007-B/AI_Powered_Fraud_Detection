# FraudShield AI — container image for one-click global deployment
# (Render / Railway / Fly.io / any Docker host). Zero pip dependencies.
FROM python:3.11-slim

WORKDIR /app
COPY . .

# The platform injects $PORT (Render/Railway); app.py falls back to 8000.
EXPOSE 8000
CMD ["python3", "app.py"]
