# AI-Scheduling-Assistant

## Table of Contents
- Introduction
- Key Features
- Success Metrics
- Setup & Requirements
- Accessing MI300 Instance
- Prerequisite (update scripts)
- Extracting Google Calendar Events
- vLLM Server (models & launch commands)
  - DeepSeek 7B Chat
  - Meta-Llama-3.1-8B-Instruct
  - LLaMA (reference)
- AI Agent (sample)
- Inputs & Outputs (input JSON and expected final output)
- Submission
- Validation (testing endpoint)
- Evaluation Criteria

---

## Introduction

Welcome to the Agentic AI Scheduling Assistant Hackathon. Build an intelligent scheduling system that leverages Agentic AI—an approach where the AI acts autonomously to achieve complex goals like scheduling, rescheduling, and optimizing calendars.

Mission: Create an AI assistant that eliminates meeting coordination back-and-forth by autonomously scheduling, rescheduling, and optimizing participant calendars.

Why Agentic AI?
- Reasoning like a human assistant (prioritizing attendees, resolving conflicts).
- Acting independently (sending follow-ups, adjusting for time zones).
- Learning from user preferences (preferred times, recurring meetings).

---

## Key Features to Consider
Your solution should aim to include:
- Autonomous Coordination: AI initiates scheduling without micromanagement.
- Dynamic Adaptability: Handles last-minute changes and conflicting priorities.
- Natural Language Interaction: Users may converse with the AI (e.g., “Schedule a meeting on Tuesday”).
- Latency: Roundtrip time (input JSON -> output JSON) should be < 10 seconds.

---

## Success Metrics
A winning solution will excel in:
- Autonomy: Minimal human intervention required.
- Accuracy: Few scheduling errors or conflicts.
- User Experience: Intuitive and time-saving.

---

## Setup & Requirements
- LLM: vLLM server running on MI300 GPU.
- Calendar APIs: Google Calendar.
- Frameworks & packages: Use license-free tools where possible.
- Development environment: Python.

---

## Accessing MI300 Instance
Follow the image and instructions provided in the repo to access the MI300 instance.

<img width="857" height="910" alt="image" src="https://github.com/user-attachments/assets/1e112e54-df82-4a53-9ca2-903c08bc2164" />

---

## Prerequisite (update local scripts)
Run the following in your notebook terminal to update local scripts:
```bash
git clone https://github.com/AMD-AI-HACKATHON/AI-Scheduling-Assistant.git
cp -r AI-Scheduling-Assistant/* ./
```

---

## Extracting Google Calendar Events
The provided notebook demonstrates how to retrieve and process Google Calendar events for a user and date range. Key steps:
- Authentication: Load user credentials from a token file.
- API Call: Fetch events between specified start/end dates using Google Calendar API.
- Data Processing: Extract event details (start/end times, attendees) and structure them.
- Output: Return a list of events with attendee counts and time slots.

Follow the notebook: Calendar_Event_Extraction
https://github.com/AMD-AI-HACKATHON/AI-Scheduling-Assistant/blob/main/Calendar_Event_Extraction.ipynb

---

## vLLM Server (models & launch commands)

vLLM provides high-throughput, low-latency inference for large language models. Below are sample commands used to start inference servers on the MI300 instance. Use the appropriate model path and tune flags as needed.

### DeepSeek LLM 7B Chat (example)
Open a new terminal on the Jupyter server and run:
```bash
HIP_VISIBLE_DEVICES=0 vllm serve /home/user/Models/deepseek-ai/deepseek-llm-7b-chat \
        --gpu-memory-utilization 0.9 \
        --swap-space 16 \
        --disable-log-requests \
        --dtype float16 \
        --max-model-len 2048 \
        --tensor-parallel-size 1 \
        --host 0.0.0.0 \
        --port 3000 \
        --num-scheduler-steps 10 \
        --max-num-seqs 128 \
        --max-num-batched-tokens 2048 \
        --distributed-executor-backend "mp"
```

### Meta-Llama-3.1-8B-Instruct (example)
```bash
HIP_VISIBLE_DEVICES=0 vllm serve /home/user/Models/meta-llama/Meta-Llama-3.1-8B-Instruct \
        --gpu-memory-utilization 0.3 \
        --swap-space 16 \
        --disable-log-requests \
        --dtype float16 \
        --max-model-len 2048 \
        --tensor-parallel-size 1 \
        --host 0.0.0.0 \
        --port 4000 \
        --num-scheduler-steps 10 \
        --max-num-seqs 128 \
        --max-num-batched-tokens 2048 \
        --distributed-executor-backend "mp"
```

### LLaMA & other models
Refer to:
vLLM_Inference_Servering_LLaMA.ipynb
https://gitenterprise.xilinx.com/asirra/AI-Scheduling-Assistant/blob/main/vLLM_Inference_Servering_LLaMA.ipynb

For DeepSeek usage examples, see:
vLLM_Inference_Servering_DeepSeek.ipynb
https://github.com/AMD-AI-HACKATHON/AI-Scheduling-Assistant/blob/main/vLLM_Inference_Servering_DeepSeek.ipynb

---

## Setting-Up AI Agent

Below is a sample AI agent snippet that parses an email and outputs processed JSON via a vLLM client. This shows expected prompt style and expected returned JSON structure.

```python
class AI_AGENT:
    def __init__(self, client, MODEL_PATH):
        self.base_url = BASE_URL
        self.model_path = MODEL_PATH

    def parse_email(self, email_text):
        response = client.chat.completions.create(
            model=self.model_path,
            temperature=0.0,
            messages=[{
                "role": "user",
                "content": f"""
                You are an Agent that helps in scheduling meetings.
                Your job is to extract Email IDs and Meeting Duration.
                You should return :
                1. List of email ids of participants (comma-separated).
                2. Meeting duration in minutes.
                3. Time constraints (e.g., 'next week').
                If the list of participants are just names, append @amd.com and return.
                Return as json with 'participants', 'time_constraints' & 'meeting_duration'.
                Strictly follow the instructions. Strictly return dict with participants' email ids, time constraints & meeting duration in minutes only.
                Do not add any other instructions or information.

                Email: {email_text}

                """
            }]
        )
        return json.loads(response.choices[0].message.content)
```

Follow the Sample_AI_Agent notebook for a complete example:
https://github.com/AMD-AI-HACKATHON/AI-Scheduling-Assistant/blob/main/Sample_AI_Agent.ipynb

---

## Inputs & Outputs

Input JSON example (what your assistant receives):
```json
{
    "Request_id": "6118b54f-907b-4451-8d48-dd13d76033a5",
    "Datetime": "19-07-2025T12:34:55",
    "Location": "IISc Bangalore",
    "From": "userone.amd@gmail.com",
    "Attendees": [
        { "email": "usertwo.amd@gmail.com" },
        { "email": "userthree.amd@gmail.com" }
    ],
    "Subject": "Agentic AI Project Status Update",
    "EmailContent": "Hi team, let's meet on Thursday for 30 minutes to discuss the status of Agentic AI Project."
}
```

Final Output JSON (the format to return — strict schema)
- Your function `your_meeting_assistant()` should accept the input JSON and return the final JSON with the added fields exactly as specified below.

Example expected final output:
```json
{
    "Request_id": "6118b54f-907b-4451-8d48-dd13d76033a5",
    "Datetime": "19-07-2025T12:34:55",
    "Location": "IISc Bangalore",
    "From": "userone.amd@gmail.com",
    "Attendees": [
        {
            "email": "userone.amd@gmail.com",
            "events": [ /* ... */ ]
        },
        {
            "email": "usertwo.amd@gmail.com",
            "events": [ /* ... */ ]
        },
        {
            "email": "userthree.amd@gmail.com",
            "events": [ /* ... */ ]
        }
    ],
    "Subject": "Agentic AI Project Status Update",
    "EmailContent": "Hi team, let's meet on Thursday for 30 minutes to discuss the status of Agentic AI Project.",
    "EventStart": "2025-07-24T10:30:00+05:30",
    "EventEnd": "2025-07-24T11:00:00+05:30",
    "Duration_mins": "30",
    "MetaData": {}
}
```
(Refer to the README original for a full example of per-attendee events.)

---

## Submission
Follow the Submission notebook:
https://github.com/AMD-AI-HACKATHON/AI-Scheduling-Assistant/blob/main/Submission.ipynb

Requirements:
- Implement def your_meeting_assistant() to take the input request JSON and return the augmented JSON (strict format).
- At hackathon end (2:00 P.M.), execute your solution and ensure your service receives JSONs on port 5000 and returns responses.

---

## Validation (testing endpoint locally)
Example test script to validate your deployed assistant:
```python
import requests, json
SERVER_URL = "<YOUR IP ADDRESS>"
INPUT_JSON_FILE = "JSON_Samples/Input_Request.json"
with open(INPUT_JSON_FILE) as f:
    input_json = json.load(f)
response = requests.post(SERVER_URL + ":5000/receive", json=input_json, timeout=10)
print(response.json())
```

---

## Evaluation Criteria
Scoring & ranking considers:
- Correctness of Output (accuracy of results).
- Roundtrip Latency (timeout: 10 sec).
- Repository maintenance (organization, documentation, commits).
- Creativity and innovation in approach.
- Overall performance and comparative ranking.

---
<!-- end of README -->
        {
            "email": "userthree.amd@gmail.com",
            "events": [
                {
                    "StartTime": "2025-07-24T10:00:00+05:30",
                    "EndTime": "2025-07-24T10:30:00+05:30",
                    "NumAttendees": 3,
                    "Attendees": [
                        "userone.amd@gmail.com",
                        "usertwo.amd@gmail.com",
                        "userthree.amd@gmail.com"
                    ],
                    "Summary": "Team Meet"
                },
                {
                    "StartTime": "2025-07-24T13:00:00+05:30",
                    "EndTime": "2025-07-24T14:00:00+05:30",
                    "NumAttendees": 1,
                    "Attendees": [
                        "SELF"
                    ],
                    "Summary": "Lunch with Customers"
                },
                {
                    "StartTime": "2025-07-24T10:30:00+05:30",
                    "EndTime": "2025-07-24T11:00:00+05:30",
                    "NumAttendees": 3,
                    "Attendees": [
                        "userone.amd@gmail.com",
                        "usertwo.amd@gmail.com",
                        "userthree.amd@gmail.com"
                    ],
                    "Summary": "Agentic AI Project Status Update"
                }
            ]
        }
    ],
    "Subject": "Agentic AI Project Status Update",
    "EmailContent": "Hi team, let's meet on Thursday for 30 minutes to discuss the status of Agentic AI Project.",
    "EventStart": "2025-07-24T10:30:00+05:30",
    "EventEnd": "2025-07-24T11:00:00+05:30",
    "Duration_mins": "30",
    "MetaData": {}
}
```
---------
### Submission :

#### Please follow : [Submission Notebook](https://github.com/AMD-AI-HACKATHON/AI-Scheduling-Assistant/blob/main/Submission.ipynb)
##### ```def your_meeting_assistant( )``` takes Meeting request JSON as Input
##### ```your_meeting_assistant( )``` returns with New Fields.  
#### At the end of the Hackathon time ( at 2:00 P.M), you must execute this code
#### We will send JSONs at Port 5000 & will receive your AI Assistant Response
#### Make sure that your Output strictly follows the specified format. 

---------
### Validation : 
#### You can Send Input JSON from your local Laptop to MI300 GPU instance and can validate the response. 

```python3
import requests
import json
SERVER_URL = "<YOUR IP ADDRESSS>"
INPUT_JSON_FILE = "JSON_Samples/Input_Request.json"
with open(INPUT_JSON_FILE) as f:
        input_json = json.load(f)
response = requests.post(SERVER_URL+":5000/receive", json=input_json, timeout=10)
print(response.json())
```
---------


### Evaluation Criteria for Scoring & Ranking :
- Correctness of Output – Accuracy and precision of the results 
- Roundtrip Latency – Speed and efficiency of processing and response ( Timeout : 10 sec ) 
- Maintenance of GitHub Repository – Code organization, documentation, and commit hygiene 
- Creativeness in Approach – Innovation, originality, and problem-solving uniqueness 
- Scoring Based on Performance – Combined assessment of correctness, latency, repo quality, and creativity 
- Ranking Methodology – Comparative evaluation to determine the best-performing solution

