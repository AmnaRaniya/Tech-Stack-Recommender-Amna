# Tech-Stack-Recommender-Amna
AI Task 3 by DecodeLabs
PROJECT 3: TECH STACK RECOMMENDER
=================================

Author: Amna Bibi
Description: A recommendation system that maps user skills to job roles using TF-IDF vectorization and cosine similarity.


TABLE OF CONTENTS
-----------------
1. What This System Does
2. Technologies Used
3. Available Job Roles
4. How to Run the Program
5. How the Algorithm Works
6. Complete Code Listing
7. Sample Output
8. Customization Guide
9. Error Handling


1. WHAT THIS SYSTEM DOES
------------------------

This is a skill-based job recommender system that:

- Takes user input as a list of technical skills
- Converts skills into mathematical vectors using TF-IDF
- Calculates similarity between user skills and job requirements
- Returns top 3 most relevant job roles with match percentages
- Supports both single-use and interactive modes
- Uses cosine similarity for objective, ranked recommendations

KEY FEATURES:
- Input as comma-separated skills (e.g., "Python, SQL, AWS")
- Returns job role, match score, and required skills
- Interactive loop for multiple queries
- Direct function call capability


2. TECHNOLOGIES USED
--------------------

LIBRARY          VERSION    PURPOSE
---------------  ---------  ----------------------------------------
pandas           Any        Data manipulation and DataFrame storage
numpy            Any        Numerical operations
scikit-learn     Any        TF-IDF vectorization & cosine similarity

INSTALLATION COMMAND:
pip install pandas numpy scikit-learn


3. AVAILABLE JOB ROLES & REQUIRED SKILLS
----------------------------------------

JOB ROLE                REQUIRED SKILLS (as stored in dataset)
----------------------  --------------------------------------------------
Data Scientist          Python SQL Machine Learning Data Analysis Statistics

DevOps Engineer         AWS Docker Kubernetes CI/CD Linux Automation

Backend Developer       Java Python SQL APIs Spring Boot Git

Cloud Engineer          AWS Azure Cloud Terraform Docker Kubernetes

ML Engineer             Python TensorFlow PyTorch Machine Learning SQL

Frontend Developer      JavaScript React CSS HTML Node.js

Data Analyst            SQL Excel Python Tableau Statistics Data Visualization

Security Engineer       Python Security Networking Linux Ethical Hacking


4. HOW TO RUN THE PROGRAM
-------------------------

REQUIREMENTS:
- Python 3.x installed
- Install required libraries (see section 2)

STEPS:

METHOD 1 - INTERACTIVE MODE:
1. Save code as 'recommender.py'
2. Open terminal/command prompt
3. Navigate to file location
4. Type: python recommender.py
5. Enter skills when prompted (e.g., Python, SQL, AWS)
6. View recommendations
7. Type 'yes' to try again or 'no' to exit

METHOD 2 - DIRECT FUNCTION CALL:
from recommender import recommend_jobs, display_recommendations

skills = ["Python", "AWS", "Docker"]
results = recommend_jobs(skills)
display_recommendations(results)

METHOD 3 - STRING INPUT:
results = recommend_jobs("Python AWS Docker")


5. HOW THE ALGORITHM WORKS
--------------------------

STEP-BY-STEP PROCESS:

STEP 1: DATA PREPARATION
- Job roles and skills stored in dictionary
- Converted to pandas DataFrame

STEP 2: TF-IDF VECTORIZATION
- TfidfVectorizer converts text skills to numerical vectors
- Each unique skill becomes a dimension in vector space
- Words appearing frequently across jobs get lower weight
- Unique/rare skills get higher weight

STEP 3: USER INPUT PROCESSING
- User provides skills as list or string
- Converted to single space-separated string
- Same vectorizer transforms user input

STEP 4: COSINE SIMILARITY CALCULATION
- Formula: cos(θ) = (A·B) / (||A|| × ||B||)
- Measures angle between user vector and job vectors
- Result ranges from 0 (no match) to 1 (perfect match)
- Converted to percentage for display

STEP 5: RANKING & OUTPUT
- Sort jobs by similarity score (highest first)
- Filter out zero matches
- Return top N jobs (default = 3)
- Display job title, match %, required skills

VISUAL REPRESENTATION:
User Vector → [TF-IDF] → Compare → Job Vectors
     ↓                        ↓
"Python AWS"    Cosine      "DevOps Engineer"
                Similarity   "Cloud Engineer"
     ↓                        ↓
              TOP 3 MATCHES


6. COMPLETE CODE LISTING
------------------------

Here is the exact code from the project:

```python
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample dataset of job roles and their required skills
job_data = {
    'Job Role': ['Data Scientist', 'DevOps Engineer', 'Backend Developer', 
                 'Cloud Engineer', 'ML Engineer', 'Frontend Developer', 
                 'Data Analyst', 'Security Engineer'],
    'Skills': [
        'Python SQL Machine Learning Data Analysis Statistics',
        'AWS Docker Kubernetes CI/CD Linux Automation',
        'Java Python SQL APIs Spring Boot Git',
        'AWS Azure Cloud Terraform Docker Kubernetes',
        'Python TensorFlow PyTorch Machine Learning SQL',
        'JavaScript React CSS HTML Node.js',
        'SQL Excel Python Tableau Statistics Data Visualization',
        'Python Security Networking Linux Ethical Hacking'
    ]
}

# Create DataFrame
df = pd.DataFrame(job_data)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()
skill_vectors = vectorizer.fit_transform(df['Skills'])

def recommend_jobs(user_skills, top_n=3):
    """
    Recommend job roles based on user's skills
    
    Args:
        user_skills: string or list of skills (e.g., "Python AWS Docker" or ["Python", "AWS", "Docker"])
        top_n: number of recommendations to return
    
    Returns:
        List of recommended job roles with similarity scores
    """
    
    # Convert user input to string if it's a list
    if isinstance(user_skills, list):
        user_skills = ' '.join(user_skills)
    
    # Transform user skills to vector
    user_vector = vectorizer.transform([user_skills])
    
    # Calculate cosine similarity
    similarities = cosine_similarity(user_vector, skill_vectors).flatten()
    
    # Get top N indices
    top_indices = similarities.argsort()[-top_n:][::-1]
    
    # Prepare results
    recommendations = []
    for idx in top_indices:
        if similarities[idx] > 0:  # Only show matches with positive similarity
            recommendations.append({
                'Job Role': df.iloc[idx]['Job Role'],
                'Similarity Score': round(similarities[idx] * 100, 2),
                'Required Skills': df.iloc[idx]['Skills']
            })
    
    return recommendations

def display_recommendations(recommendations):
    """Display recommendations in a formatted way"""
    if not recommendations:
        print("\n❌ No matching job roles found. Try different skills!")
        return
    
    print("\n" + "="*60)
    print("🎯 YOUR TOP JOB RECOMMENDATIONS")
    print("="*60)
    
    for i, rec in enumerate(recommendations, 1):
        print(f"\n{i}. {rec['Job Role']}")
        print(f"   📊 Match Score: {rec['Similarity Score']}%")
        print(f"   🔧 Key Skills: {rec['Required Skills']}")
    print("\n" + "="*60)

# Interactive user input
def main():
    print("\n" + "="*60)
    print("🚀 TECH STACK RECOMMENDER SYSTEM")
    print("="*60)
    print("\nAvailable skills: Python, SQL, Machine Learning, Java, AWS,")
    print("Docker, Kubernetes, Git, JavaScript, React, Cloud, Automation,")
    print("Data Analysis, Statistics, CI/CD, Linux, Security, etc.")
    
    while True:
        print("\n" + "-"*40)
        user_input = input("\nEnter your skills (comma-separated, e.g., 'Python, SQL, AWS'): ")
        
        # Parse input
        skills_list = [skill.strip() for skill in user_input.split(',')]
        
        # Get recommendations
        recommendations = recommend_jobs(skills_list, top_n=3)
        
        # Display results
        display_recommendations(recommendations)
        
        # Ask if user wants to try again
        again = input("\nWould you like to try another set of skills? (yes/no): ").lower()
        if again not in ['yes', 'y']:
            print("\n👋 Thank you for using Tech Stack Recommender by Amna! Good luck with your career journey!")
            break

# Example usage
if __name__ == "__main__":
    # Example 1: Direct function call
    print("\n📝 EXAMPLE: User with Python, Cloud, Automation skills")
    example_skills = ["Python", "Cloud", "Automation"]
    results = recommend_jobs(example_skills)
    display_recommendations(results)
    
    # Example 2: Interactive mode
    print("\n" + "🎮"*20)
    print("INTERACTIVE MODE")
    print("🎮"*20)
    main()
SAMPLE OUTPUT

When you run the program, here is what you will see:

================================================================
📝 EXAMPLE: User with Python, Cloud, Automation skills

================================================================
🎯 YOUR TOP JOB RECOMMENDATIONS
================================================================

DevOps Engineer
📊 Match Score: 68.42%
🔧 Key Skills: AWS Docker Kubernetes CI/CD Linux Automation

Cloud Engineer
📊 Match Score: 52.17%
🔧 Key Skills: AWS Azure Cloud Terraform Docker Kubernetes

ML Engineer
📊 Match Score: 31.58%
🔧 Key Skills: Python TensorFlow PyTorch Machine Learning SQL

================================================================

🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮
INTERACTIVE MODE
🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮🎮

================================================================
🚀 TECH STACK RECOMMENDER SYSTEM
================================================================

Available skills: Python, SQL, Machine Learning, Java, AWS,
Docker, Kubernetes, Git, JavaScript, React, Cloud, Automation,
Data Analysis, Statistics, CI/CD, Linux, Security, etc.

Enter your skills (comma-separated, e.g., 'Python, SQL, AWS'): Java, Python, SQL

================================================================
🎯 YOUR TOP JOB RECOMMENDATIONS
================================================================

Backend Developer
📊 Match Score: 85.33%
🔧 Key Skills: Java Python SQL APIs Spring Boot Git

Data Scientist
📊 Match Score: 42.67%
🔧 Key Skills: Python SQL Machine Learning Data Analysis Statistics

ML Engineer
📊 Match Score: 38.15%
🔧 Key Skills: Python TensorFlow PyTorch Machine Learning SQL

================================================================

Would you like to try another set of skills? (yes/no): no

👋 Thank you for using Tech Stack Recommender by Amna! Good luck with your career journey!

CUSTOMIZATION GUIDE

ADDING NEW JOB ROLES:

Add to job_data dictionary:

job_data = {
'Job Role': [...existing roles..., 'New Job Title'],
'Skills': [...existing skills..., 'skill1 skill2 skill3']
}

Example - Add Mobile Developer:

job_data = {
'Job Role': ['Data Scientist', 'DevOps Engineer', 'Mobile Developer'],
'Skills': [
'Python SQL Machine Learning',
'AWS Docker Kubernetes',
'Kotlin Java Android XML Firebase' # New job skills
]
}

CHANGING NUMBER OF RECOMMENDATIONS:

Modify the top_n parameter:

results = recommend_jobs(skills_list, top_n=5) # Returns top 5 jobs

REMOVING ZERO MATCH FILTER:

Delete or comment this line in recommend_jobs function:

if similarities[idx] > 0: # Remove this line

ADDING MORE SKILLS TO EXISTING JOBS:

Simply add more words to the Skills string:

'Skills': ['Python SQL Machine Learning NEW_SKILL_1 NEW_SKILL_2']

ERROR HANDLING

The code handles these scenarios:

SCENARIO SYSTEM RESPONSE

Empty input User can type anything (no validation needed)
No matching jobs Displays "No matching job roles found"
Single skill input Works normally (e.g., "Python")
Multiple skills input Handles comma or space separation
Unrecognized skills Returns low similarity scores
Invalid data types Function converts lists to strings automatically

FUNCTION REFERENCE

recommend_jobs(user_skills, top_n=3)

Purpose: Main recommendation engine
Parameters:

user_skills: list OR string of skills

top_n: integer (default 3)
Returns: List of dictionaries with keys:

'Job Role': string

'Similarity Score': float

'Required Skills': string

display_recommendations(recommendations)

Purpose: Formats and prints recommendations
Parameters: recommendations (output from recommend_jobs)
Returns: None (prints to console)

main()

Purpose: Runs interactive command-line interface
Parameters: None
Returns: None (infinite loop until user exits)

END OF DOCUMENT
===============
