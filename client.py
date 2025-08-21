import requests

url = "http://127.0.0.1:8000/predict"

data = {"text": "The movie was absolutely fantastic!"}

response = requests.post(url, json=data)

print("Response:", response.json())
texts = [
    "I love this movie!",
    "This was the worst experience ever.",
    "It's okay, nothing special."
]

for t in texts:
    response = requests.post(url, json={"text": t})
    print(f"Input: {t} → Output: {response.json()}")
