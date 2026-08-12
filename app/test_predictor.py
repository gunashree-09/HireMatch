from app.predictor import predict_candidate


resume = """
Python developer with 3 years of experience.
Strong skills in Python, SQL, Docker and Machine Learning.
Experience building REST APIs and data processing pipelines.
"""


jd = """
We are looking for a Python developer with experience in
Python, SQL, Docker, AWS and Machine Learning.
Experience with REST APIs is preferred.
"""


result = predict_candidate(
    resume,
    jd,
    filename="test_resume.pdf"
)


print("\n")
print("=" * 60)
print("PREDICTION RESULT")
print("=" * 60)

for key, value in result.items():

    print(
        f"{key}: {value}"
    )