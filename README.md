⚡ SmartCharging Analytics Dashboard
Uncover EV charging patterns with AI-powered insights

Streamlit • Python • scikit-learn • Folium

📖 Overview

SmartCharging Analytics is an interactive dashboard designed to analyze Electric Vehicle (EV) charging station data using advanced data mining and machine learning techniques.

It generates synthetic EV charging data and provides deep insights into usage patterns, infrastructure performance, and optimization strategies.

Built with Streamlit, this dashboard helps stakeholders make data-driven decisions for improving EV charging networks.

✨ Features

📊 Exploratory Data Analysis

Charger type distribution (pie + bar charts)
Cost analysis by operator
Usage vs distance visualization
Rating distribution with statistical insights
Network growth timeline
Feature correlation heatmap

🗺️ Interactive Geo Visualization

Cluster-based station mapping
Heatmaps for usage intensity
Dynamic marker visualization
Detailed station popups
Geographic distribution insights

🎯 Clustering Analysis

K-Means clustering with Elbow Method
DBSCAN clustering support
Automated cluster interpretation
Cluster summary statistics
Geographic cluster visualization

🔗 Association Rule Mining

Apriori algorithm for pattern discovery
Feature relationship analysis
Lift, confidence, and support metrics
Cross-feature insights (usage, cost, ratings, etc.)

🚨 Anomaly Detection

Isolation Forest algorithm
Detection of unusual station behavior
High-usage and high-maintenance anomalies
Visual anomaly highlighting
Anomaly distribution analysis

💡 AI-Powered Recommendations

Infrastructure expansion strategies
Pricing optimization insights
Operator benchmarking
Renewable energy adoption suggestions
Investment priority matrix

🛠️ Tech Stack

Technology	Purpose
Streamlit	Web application framework
Pandas	Data manipulation
NumPy	Numerical computations
Matplotlib	Data visualization
Seaborn	Statistical visualization
Folium	Interactive maps
scikit-learn	Machine learning
mlxtend	Association rule mining
SciPy	Statistical functions

📁 Project Structure
smartcharging-analytics/
│
├── app.py                # Main Streamlit application
├── requirements.txt     # Python dependencies
├── README.md            # Project documentation



🎮 Usage Guide
▶️ Run the App
pip install -r requirements.txt
streamlit run app.py
🎛️ Sidebar Controls
Number of Clusters → Adjust segmentation (2–8)
Anomaly Sensitivity → Control anomaly detection (1%–10%)
Charger Type Filter → Filter dataset dynamically


📌 Navigation Tabs

Overview → Data distributions & correlations
Station Map → Interactive geographic visualization
Clustering → Customer/station segmentation
Associations → Pattern discovery
Anomalies → Detect unusual behavior
Recommendations → Strategic insights
📊 Dataset

This project uses synthetically generated EV charging data, including:

Charger types (AC Level 1, Level 2, DC Fast)
Station operators
Usage patterns
Costs and ratings
Geographic coordinates
Renewable energy sources

👉 Data is generated inside the app using a custom function

📈 Sample Insights

The dashboard automatically identifies:

High-traffic charging hubs
Most efficient operators
Cost vs usage relationships
Urban vs rural usage patterns
High-maintenance stations
Renewable energy adoption trends
🚀 Future Improvements
Real-world EV dataset integration
Live API-based station tracking
