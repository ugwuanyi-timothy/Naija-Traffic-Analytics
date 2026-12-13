# Naija Traffic Analytics



### Vehicle Detection and Traffic Analysis on Nigerian Roads Using YOLOv8



## About the Project



Naija Traffic Analytics is a computer vision project I developed to explore how artificial intelligence can be used to monitor and analyse road traffic in 



Nigeria.



The idea was to build a system that could identify different type of vehicles, track their movement and estimate traffic volume from recorded road videos.



One of the main interests in this project was the detection of Keke (tricycles), which are a common means of transportation in many Nigerian cities.



I combined YOLOv8, ByteTrack and OpenCV to build the vehicle detection and tracking system, then developed a Streamlit dashboard to make the results easier



to view and analyse.



## Project Objectives



The main objectives were to:



- Detect and classify different categories of vehicles on Nigerian roads.

- Track detected vehicles across consecutive video frames.

- Count vehicles moving in upward and downward directions.

- Analyse traffic volume by vehicle category and time interval.

- Generate traffic reports for further analysis.

- Build an interactive dashboard for viewing traffic information.



## Technologies and Tools



| Technology | Purpose |

|---|---|

| Python | Main programming language |

| YOLOv8 | Vehicle detection and classification |

| ByteTrack | Vehicle tracking |

| OpenCV | Video processing and annotation |

| Streamlit | Interactive dashboard |

| Pandas | Traffic data processing |

| Plotly | Data visualisation |

| Jupyter Notebook | Model development and experimentation |



## Dataset and Model Training



I used the Keke-Aware Vehicle Counting Dataset, which contains six vehicle categories:



1. Bicycle

2. Bus

3. Keke

4. Car

5. Motorcycle

6. Truck



I selected YOLOv8n because of its lightweight architecture and suitability for working with limited computing resources.



The model was fine-tuned for **10 epochs**, using a CPU-based environment and an image size of 416 pixels.



This initial training experiment provided the detection model used in the traffic analytics application.



## System Implementation



The system was developed in stages:



1. **Vehicle Detection:** YOLOv8 identifies vehicles in video frames and assigns them to their respective categories.

2. **Vehicle Tracking:** ByteTrack assigns tracking IDs to detected vehicles and follows their movement across consecutive frames.

3. **Directional Counting:** A virtual line is placed across the video frame to count vehicles crossing in upward and downward directions.

4. **Traffic Analysis:** The collected records are organised by vehicle category, direction and time interval.

5. **Report Generation:** Traffic records and summary statistics are exported as CSV files.

6. **Dashboard Development:** Streamlit brings the different components together in an interactive application where users can upload traffic videos and view the results.



## Project Results



The system was tested using recorded traffic videos. During testing, it successfully processed a 10-minute video and generated vehicle detection, tracking



and traffic-counting results.



The application also provides traffic statistics and downloadable reports for further analysis.



### Vehicle Detection



![Vehicle Detection](Images/vehicle_detection.png)



### Vehicle Tracking



![Vehicle Tracking](Images/vehicle_tracking.png)



### Directional Vehicle Counting



![Directional Counting](Images/directional_counting.png)



### Traffic Analysis



![Traffic Analysis](Images/traffic_analysis.png)



### Streamlit Dashboard



![Traffic Dashboard](Images/dashboard.png)



## Project Structure



```text

Naija-Traffic-Analytics/

│

├── Notebook/

│ └── Naija_Traffic_Analytics.ipynb

│

├── Images/

│

├── Traffic report/

│

├── Traffic dashboard/

│

├── requirements.txt

├── README.md

└── .gitignore

```



## Running the Application



To run the dashboard locally:



**1. Clone the repository**



```bash

git clone YOUR_GITHUB_REPOSITORY_URL

```



**2. Navigate into the project folder**



```bash

cd Naija-Traffic-Analytics

```



**3. Install the required libraries**



```bash

pip install -r requirements.txt

```



**4. Obtain the trained model and place it in the dashboard's `models` folder as `best.pt`.**



**5. Start the Streamlit dashboard**



```bash

python -m streamlit run "Traffic dashboard/app.py"

```



The dashboard will open in your browser, where you can upload a traffic video and explore the reslts.



*Note: The dataset and trained model are not included in the repository and must be obtained separately.*



## Limitations and Future Improvements



Although the application worked successfully during video testing, there are areas that require further improvement.



The model was trained for only 10 epochs, so additional training and evaluation may improve its detection performance, particularly for Keke.



Other areas for future development include:



- Improving detection performance across all vehicle categories.

- Evaluating the accuracy of vehicle counts against manually verified results.

- Improving tracking reliability when vehicles overlap or become temporarily hidden.

- Experimenting with longer training and different model configurations.

- Improving processing speed through more powerful hardware.



## Conclusion



Working on Naija Traffic Analytics gave me practical experience in applying deep learning and computer vision to a real-world transportation problem.



By combining vehicle detection, object tracking, video processing and data visualisation, I developed a functional application that can identify vehicles, 



follow their movement, estimate directional traffic volume and present the results through an interactive dashboard.



While there is still room for improvement, the project provides a foundation for exploring AI-assisted traffic monitoring and management solutions suited 



to Nigerian road conditions.



