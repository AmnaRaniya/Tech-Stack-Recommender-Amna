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