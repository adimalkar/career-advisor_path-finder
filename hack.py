
import hashlib
import hmac
import json
import os
import secrets

import boto3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError

from data_processing import CareerDataProcessor

# Initialize AWS Bedrock client
bedrock = boto3.client(
    service_name="bedrock-runtime",
    region_name="us-east-1",
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
)

# User database simulation (in production, use a real database)
if 'users_db' not in st.session_state:
    st.session_state.users_db = {}
if 'current_user' not in st.session_state:
    st.session_state.current_user = None
if 'user_data' not in st.session_state:
    st.session_state.user_data = {}

# Authentication functions
_PBKDF2_ITERATIONS = 100_000


def _hash_password(password, salt=None):
    salt_bytes = salt if salt is not None else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, _PBKDF2_ITERATIONS)
    return f"{salt_bytes.hex()}:{digest.hex()}"


def _verify_password(password, stored_hash):
    if not isinstance(password, str) or not isinstance(stored_hash, str) or ":" not in stored_hash:
        return False
    salt_hex, expected_hex = stored_hash.split(":", 1)
    if not salt_hex or not expected_hex:
        return False
    try:
        salt_bytes = bytes.fromhex(salt_hex)
        expected_bytes = bytes.fromhex(expected_hex)
    except ValueError:
        return False
    if not salt_bytes or not expected_bytes:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, _PBKDF2_ITERATIONS)
    return hmac.compare_digest(actual, expected_bytes)


def create_account(username, password):
    if not isinstance(username, str) or not isinstance(password, str):
        return False
    normalized_username = username.strip()
    if not normalized_username or not password:
        return False
    if normalized_username in st.session_state.users_db:
        return False
    st.session_state.users_db[normalized_username] = {
        'password_hash': _hash_password(password),
        'profile_complete': False
    }
    return True


_PROFILE_WIDGET_KEYS = (
    'profile_role', 'profile_salary', 'profile_location',
    'profile_experience', 'profile_skills', 'profile_education',
)


def _clear_profile_widget_state():
    for key in _PROFILE_WIDGET_KEYS:
        st.session_state.pop(key, None)


def _copy_profile_data(profile):
    if not isinstance(profile, dict):
        return {}
    copied = dict(profile)
    if isinstance(copied.get("skills"), list):
        copied["skills"] = list(copied["skills"])
    return copied


def login(username, password):
    if not isinstance(username, str) or not isinstance(password, str):
        return False
    normalized_username = username.strip()
    if not normalized_username or normalized_username not in st.session_state.users_db:
        return False
    user_record = st.session_state.users_db[normalized_username]
    if _verify_password(password, user_record['password_hash']):
        st.session_state.current_user = normalized_username
        st.session_state.user_data = _copy_profile_data(user_record.get('profile'))
        _clear_profile_widget_state()
        return True
    return False

# Profile management
def save_profile(role, salary, location, skills, experience, education):
    current_user = st.session_state.current_user
    if current_user is None or current_user not in st.session_state.users_db:
        return False
    profile = {
        "current_role": role,
        "current_salary": salary,
        "location": location,
        "skills": list(skills) if isinstance(skills, list) else skills,
        "years_experience": experience,
        "education": education
    }
    st.session_state.user_data = _copy_profile_data(profile)
    st.session_state.users_db[current_user]['profile'] = _copy_profile_data(profile)
    st.session_state.users_db[current_user]['profile_complete'] = True
    return True

# App layout
st.set_page_config(layout="wide", page_title="AI Career Navigator", page_icon="💼")

# Authentication sidebar
with st.sidebar:
    st.title("Account")
    
    if st.session_state.current_user is None:
        # Login/Signup form
        auth_tab = st.radio("", ["Login", "Sign Up"])
        
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        
        if auth_tab == "Login":
            if st.button("Login"):
                if login(username, password):
                    st.success("Logged in successfully!")
                else:
                    st.error("Invalid credentials")
        else:
            if st.button("Create Account"):
                if create_account(username, password):
                    st.success("Account created! Please login.")
                elif (
                    not isinstance(username, str)
                    or not username.strip()
                    or not isinstance(password, str)
                    or not password
                ):
                    st.error("Username and password are required")
                else:
                    st.error("Username already exists")
    else:
        # Profile management
        st.success(f"Welcome, {st.session_state.current_user}!")
        if st.button("Logout"):
            st.session_state.current_user = None
            st.session_state.user_data = {}
            _clear_profile_widget_state()
            st.rerun()
        
        # Profile edit form
        with st.expander("Edit Profile"):
            role_options = [
                'Data Scientist', 'Software Engineer', 'Data Analyst',
                'ML Engineer', 'Product Manager', 'DevOps Engineer',
            ]
            saved_role = st.session_state.user_data.get('current_role')
            role = st.selectbox(
                "Current Role",
                options=role_options,
                index=role_options.index(saved_role) if saved_role in role_options else 0,
                key='profile_role',
            )

            salary = st.number_input(
                "Current Salary ($)",
                min_value=30000,
                max_value=500000,
                value=st.session_state.user_data.get('current_salary', 90000),
                step=5000,
                key='profile_salary',
            )

            location_options = [
                'Austin, TX', 'San Francisco, CA', 'New York, NY',
                'Chicago, IL', 'Seattle, WA', 'Remote',
            ]
            saved_location = st.session_state.user_data.get('location')
            location = st.selectbox(
                "Location",
                options=location_options,
                index=location_options.index(saved_location) if saved_location in location_options else 0,
                key='profile_location',
            )

            experience = st.slider(
                "Years of Experience",
                min_value=0,
                max_value=30,
                value=st.session_state.user_data.get('years_experience', 3),
                key='profile_experience',
            )

            skills = st.multiselect(
                "Your Skills",
                options=[
                    'Python', 'R', 'SQL', 'Machine Learning', 'AWS',
                    'TensorFlow', 'PySpark', 'Tableau', 'Java', 'JavaScript',
                    'Docker', 'Kubernetes', 'React', 'Node.js',
                ],
                default=st.session_state.user_data.get('skills', ['Python', 'Machine Learning', 'SQL']),
                key='profile_skills',
            )

            edu_options = ["Bachelor's", "Master's", "PhD", "Bootcamp", "Other"]
            saved_edu = st.session_state.user_data.get('education')
            education = st.selectbox(
                "Highest Education",
                options=edu_options,
                index=edu_options.index(saved_edu) if saved_edu in edu_options else 0,
                key='profile_education',
            )

            if st.button("Save Profile"):
                save_profile(role, salary, location, skills, experience, education)
                st.success("Profile saved!")
# Data visualization generation with Titan
def generate_visualization_data(prompt):
    response = bedrock.invoke_model(
        modelId="amazon.titan-text-express-v1",
        body=json.dumps({"inputText": prompt})
    )
    result = json.loads(response['body'].read())
    try:
        return json.loads(result['results'][0]['outputText'])
    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as e:
        return {"error": f"Failed to parse visualization data: {e}"}


# Resume processing
# def extract_text_from_file(uploaded_file):
#     if uploaded_file.type == "application/pdf":
#         reader = PdfReader(uploaded_file)
#         return "\n".join([page.extract_text() for page in reader.pages])
#     elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
#         doc = Document(uploaded_file)
#         return "\n".join([para.text for para in doc.paragraphs])
#     return uploaded_file.getvalue().decode("utf-8")

# Load CSV file
_default_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eda_data.csv")
file_path = _default_csv if os.path.exists(_default_csv) else "/content/eda_data.csv"
processor = CareerDataProcessor(data_path=file_path)
df = processor.df

# Ensure salary columns are numeric
if df is not None:
    for col in ("min_salary", "max_salary", "avg_salary"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")


def skill_assessment_radar(user_data, df):
    skills = ['python_yn', 'R_yn', 'spark', 'aws', 'excel']  # Skills from dataset
    skill_labels = ['Python', 'R', 'Spark', 'AWS', 'Excel']

    # User's skill proficiency levels (0-10 scale)
    user_skill_set = {
        CareerDataProcessor._normalize_skill_key(s)
        for s in (user_data.get('skills') or [])
        if isinstance(s, str) and s.strip()
    }
    user_skills = {
        'python_yn': 8 if 'python' in user_skill_set else 3,
        'R_yn': 6 if 'r' in user_skill_set else 3,
        'spark': 7 if 'spark' in user_skill_set else 3,
        'aws': 9 if 'aws' in user_skill_set else 2,
        'excel': 7 if 'excel' in user_skill_set else 3,
    }

    # Filter dataset for matching job role (case-insensitive literal substring match)
    current_role = user_data.get('current_role') or ''
    role_df = CareerDataProcessor._filter_dataframe_by_role(df, current_role)
    if role_df.empty:
        st.warning("📢 No matching job postings found for your role to compute industry benchmarks.")
        return

    # Compute mean industry skill levels (1 if skill present, 0 otherwise)
    skill_masks = CareerDataProcessor._extract_skill_masks(role_df)
    industry_means = {
        col: (float(skill_masks[label].mean()) * 10.0 if label in skill_masks else 0.0)
        for col, label in zip(skills, skill_labels)
    }

    # Prepare data for plotting
    user_scores = [user_skills[skill] for skill in skills]
    industry_scores = [industry_means[skill] for skill in skills]

    angles = np.linspace(0, 2 * np.pi, len(skills), endpoint=False).tolist()
    user_scores += user_scores[:1]  # Close the circle
    industry_scores += industry_scores[:1]
    angles += angles[:1]

    # Plot radar chart
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"polar": True})
    
    ax.plot(angles, user_scores, linewidth=2, linestyle='solid', label="Your Skills", color='b')
    ax.fill(angles, user_scores, alpha=0.25, color='b')

    ax.plot(angles, industry_scores, linewidth=2, linestyle='dashed', label="Industry Average", color='r')
    ax.fill(angles, industry_scores, alpha=0.15, color='r')

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(skill_labels)
    ax.set_title(f"{current_role or 'Selected Role'} Skill Comparison", size=14)
    ax.legend(loc="upper right")

    st.pyplot(fig)
    plt.close(fig)



def salary_projection(user_data):
    st.warning("📢 Coming soon when sufficient data is available!")
    return
    current_salary = user_data['current_salary']
    years_experience = user_data['years_experience']
    
    # Simple salary projection (can be made more complex with models)
    projection_years = [years_experience + i for i in range(1, 6)]
    projected_salary = [current_salary * (1 + 0.05)**i for i in range(1, 6)]  # Assuming 5% annual growth
    
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(projection_years, projected_salary, marker='o')
    ax.set_xlabel("Years of Experience")
    ax.set_ylabel("Salary ($)")
    ax.set_title(f"5-Year Salary Projection for {user_data['current_role']}")
    ax.grid(True)
    st.pyplot(fig)

def location_salary_comparison(user_data, df):
    location = CareerDataProcessor._normalize_location(user_data.get('location'))
    if df is None or df.empty or 'Location' not in df.columns or not location:
        st.warning("📢 Coming soon when sufficient data is available!")
        return

    location_mask = df['Location'].apply(CareerDataProcessor._normalize_location).eq(location)
    location_data = df[location_mask].copy()
    location_data['normalized_location'] = location
    location_data['annual_salary'] = CareerDataProcessor._extract_annual_salaries(location_data)
    location_data = location_data.dropna(subset=['annual_salary'])
    if location_data.empty:
        st.warning(f"📢 No salary records found for {location}.")
        return

    # Box plot for salary comparison based on location
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(x='normalized_location', y='annual_salary', data=location_data, ax=ax)
    ax.set_xlabel("Location")
    ax.set_title(f"Salary Distribution in {location}")
    ax.set_ylabel("Average Annual Salary ($)")
    st.pyplot(fig)
    plt.close(fig)


def education_salary_comparison(user_data, df):
    if df is None or df.empty or 'education' not in df.columns:
        st.warning("📢 Coming soon when sufficient data is available!")
        return
    has_salary_col = (
        'avg_salary' in df.columns
        or 'Salary Estimate' in df.columns
        or ('min_salary' in df.columns and 'max_salary' in df.columns)
    )
    if not has_salary_col:
        st.warning("📢 Coming soon when sufficient data is available!")
        return
    raw_education = user_data.get('education')
    education = raw_education.strip() if isinstance(raw_education, str) else ''
    if not education or education.lower() in CareerDataProcessor._INVALID_PLACEHOLDERS:
        st.warning("📢 Coming soon when sufficient data is available!")
        return
    normalized_edu = CareerDataProcessor._as_str_series(df['education']).str.strip().str.lower()
    education_data = df[normalized_edu.eq(education.lower())].copy()
    if education_data.empty:
        st.warning(f"📢 No salary records found for education level: {education}.")
        return

    education_data['education_label'] = education
    education_data['annual_salary'] = CareerDataProcessor._extract_annual_salaries(education_data)
    education_salary = education_data.groupby('education_label')['annual_salary'].mean().dropna()
    if education_salary.empty:
        st.warning("📢 Coming soon when sufficient data is available!")
        return

    # Bar chart comparing salaries based on education level
    current_role = user_data.get('current_role') or 'Selected Role'
    fig, ax = plt.subplots(figsize=(8, 5))
    education_salary.plot(kind='bar', ax=ax)
    ax.set_title(f"Average Salary by Education Level for {current_role}")
    ax.set_ylabel("Average Annual Salary ($)")
    st.pyplot(fig)
    plt.close(fig)


def skills_vs_salary(user_data, df):
    skills = user_data.get('skills') or []
    if df is None or df.empty or not skills:
        st.warning("📢 Coming soon when sufficient data is available!")
        return

    current_role = user_data.get('current_role') or ''
    role_df = CareerDataProcessor._filter_dataframe_by_role(df, current_role)
    impact = CareerDataProcessor._compute_skill_salary_impact(role_df, skills=skills)
    chart_rows = [
        {"Skill": skill_name, "Average Salary ($)": metrics["with_skill_avg"]}
        for skill_name, metrics in impact.items()
        if metrics["with_skill_avg"] is not None
    ]
    if not chart_rows:
        st.warning("📢 No matching skill salary data found for your role and selected skills.")
        return

    chart_df = pd.DataFrame(chart_rows)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x='Skill', y='Average Salary ($)', data=chart_df, ax=ax)
    ax.set_title(f"Average Annual Salary by Skill for {current_role or 'Selected Role'}")
    ax.set_ylabel("Average Annual Salary ($)")
    st.pyplot(fig)
    plt.close(fig)



# Main app content
if st.session_state.current_user is None:
    st.warning("Please login or create an account to continue")
else:
    # Check if profile is complete
    if not st.session_state.users_db[st.session_state.current_user]['profile_complete']:
        st.warning("Please complete your profile in the sidebar")
    else:
        # Tab navigation
        tab1, tab2 = st.tabs(["🏠 Career Chat", "📊 Career Insights"])
        
        with tab1:
            st.header("AI Career Assistant")
            
            

            # Ensure chat history is a dictionary
            if "chat_history" not in st.session_state or not isinstance(st.session_state.chat_history, dict):
                st.session_state.chat_history = {}

            # Ensure user data exists
            if "user_data" not in st.session_state:
                st.session_state.user_data = {
                    "current_role": "Unknown",
                    "current_salary": 0,
                    "location": "Unknown",
                    "years_experience": 0,
                    "skills": [],
                    "education": "Unknown"
                }

            # Ensure chat history for current user
            if st.session_state.current_user not in st.session_state.chat_history:
                st.session_state.chat_history[st.session_state.current_user] = []

            # Get the current user's chat history
            current_chat = st.session_state.chat_history[st.session_state.current_user]

            for message in current_chat:
                with st.chat_message(message["role"]):
                    st.write(message["content"])

            # Chat interface
            user_input = st.chat_input("Ask about salaries, skills...")

            if user_input:
                # Add user message to chat history
                current_chat.append({"role": "user", "content": user_input})
                with st.chat_message("user"):
                    st.write(user_input)

                # Generate response with context
                raw_user_data = st.session_state.user_data
                user_data = raw_user_data if isinstance(raw_user_data, dict) else {}
                raw_salary = user_data.get('current_salary', 0)
                is_numeric_salary = (
                    isinstance(raw_salary, (int, float))
                    and not isinstance(raw_salary, bool)
                )
                salary_str = f"${raw_salary:,}" if is_numeric_salary else str(raw_salary)
                raw_skills = user_data.get('skills') or []
                skills_str = (
                    ', '.join(str(s) for s in raw_skills)
                    if isinstance(raw_skills, (list, tuple, set))
                    else str(raw_skills)
                )
                context = f"""
                User Profile:
                - Role: {user_data.get('current_role', 'Unknown')}
                - Salary: {salary_str}
                - Location: {user_data.get('location', 'Unknown')}
                - Experience: {user_data.get('years_experience', 0)} years
                - Skills: {skills_str}
                - Education: {user_data.get('education', 'Unknown')}
                """

                prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
                You are a career advisor with access to this user profile:
                {context}
                Provide personalized advice based on their details.<|eot_id|>
                <|start_header_id|>user<|end_header_id|>
                {user_input}<|eot_id|>
                <|start_header_id|>assistant<|end_header_id|>"""

                try:
                    response = bedrock.invoke_model(
                        body=json.dumps({
                            "prompt": prompt,
                            "max_gen_len": 1024,
                            "temperature": 0.7
                        }),
                        modelId="meta.llama3-70b-instruct-v1:0"
                    )
                    body_content = response['body'].read().decode('utf-8')
                    reply = json.loads(body_content)
                except (
                    BotoCoreError,
                    ClientError,
                    json.JSONDecodeError,
                    KeyError,
                    TypeError,
                    ValueError,
                    RuntimeError,
                ) as exc:
                    st.error(f"Failed to retrieve assistant response: {exc}")
                    reply = {}

                # Display and persist the result from the model
                if isinstance(reply, dict) and 'generation' in reply:
                    generation = reply['generation']
                    current_chat.append({"role": "assistant", "content": generation})
                    with st.chat_message("assistant"):
                        st.write(generation)

        
        with tab2:
            st.header("AI-Powered Career Visualizations")

            with st.expander("🛠️ Skill Assessment Radar"):
                if st.button("Generate Skill Radar"):
                    skill_assessment_radar(st.session_state.user_data, df)

            # Salary Projection
            with st.expander("💰 Salary Growth Projection"):
                if st.button("Generate Salary Projection"):
                    salary_projection(st.session_state.user_data)

            # Location-based Salary Comparison
            with st.expander("📍 Location-based Salary Comparison"):
                if st.button("Generate Location Salary Comparison"):
                    location_salary_comparison(st.session_state.user_data, df)

            # # Education-based Salary Comparison
            with st.expander("🎓 Education vs Salary Comparison"):
                if st.button("Generate Education Salary Comparison"):
                    education_salary_comparison(st.session_state.user_data, df)

            # Skills vs Salary Comparison
            with st.expander("💡 Skills vs Salary Comparison"):
                if st.button("Generate Skills Salary Comparison"):
                    skills_vs_salary(st.session_state.user_data, df)
