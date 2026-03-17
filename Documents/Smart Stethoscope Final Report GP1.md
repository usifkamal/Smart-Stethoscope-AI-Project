![../Desktop/aum%20logo.png](media/image1.png){width="3.9368055555555554in" height="0.9840277777777777in"}

**American University of the Middle East**

College of Engineering and Technology

B.Sc. [Computer Engineering]{.mark}

***Graduation Project I***

***Final Report***

**Smart Stethoscope for  
Automated Pulmonary  
Disease Detection**

***Academic Year:** 2025 -- 2026*

***Semester:** Fall 2025*

***Course Title and Code:** [CE400 ]{.mark}*

| Authors (Name, ID, Major): |     |     |
|----------------------------|-----|-----|
|                            |     |     |
|                            |     |     |
|                            |     |     |
|                            |     |     |
|                            |     |     |
| Supervisor:                |     |     |

Table 1: Trade-offs and Compromises

*  
*

*Abstract*:

> Pulmonary diseases like pneumonia, asthma and chronic obstructive pulmonary disease represent some of the major health problems for which early and accurate detection is needed. Traditional stethoscopes rely primarily on a doctor\'s hearing and experience and sometimes the diagnosis goes undetected or is delayed. To overcome this problem our project is based on the development of a Smart Stethoscope for Automated Pulmonary Disease Detection. In this first stage of the project, we conducted a detailed literature review to understand how modern digital stethoscope, and artificial intelligence can be used to recognize abnormal lung sounds. By comparing different studies and evaluating the different design ideas, we chose the best solution that combines a digital microphone with sound analysis using machine learning for reliable detection of breathing abnormalities. In selected solution, the functionality of the MEMS microphone, micro controller, Bluetooth Low Energy module and rechargeable battery works together to allow for continuous sound collection from the lungs, filtration of noise and transmission wirelessly in a small wearable patch. The two dimensional CNN-based model detect events with high accuracy over long term recordings which proves the possibility of continuous monitoring and reliability. Throughout the project we used project management, breaking down our tasks in a Gantt chart, equally separating the workload, and cooperating to overcome obstacles such as balance of workloads and decision making. Engineering considerations such as safety, ethical guidelines, and environmental and social impact were also reviewed in order to ensure that our future device will be safe and respectful to the user and appropriate for the local and regional healthcare needs. The result of this phase is a clear understanding of the problem and a well defined solution approach. In the next stage of the project, we will be shifting from research to practical implementation by designing and developing the hardware prototype. This future work will enable us to test our proposed solution and move towards making an affordable, portable and intelligent stethoscope that can provide support to healthcare workers and better early detection of lung diseases.

# Table of Contents {#table-of-contents .TOC-Heading}

[I. Introduction [4](#introduction)](#introduction)

[1. Problem Definition Statement \[PI-1.a\] [4](#problem-definition-statement-pi-1.a)](#problem-definition-statement-pi-1.a)

[2. Project objectives \[PI-1.b\] [4](#project-objectives-pi-1.b)](#project-objectives-pi-1.b)

[3. Overview of Design Process \[PI-2.a\] [5](#overview-of-design-process-pi-2.a)](#overview-of-design-process-pi-2.a)

[II. Background and Literature Review \[PI-3.a\] [6](#background-and-literature-review-pi-3.a)](#background-and-literature-review-pi-3.a)

[III. Conceptual Design [20](#conceptual-design)](#conceptual-design)

[1. Defining the Problem requirements \[PI 2.a\] [20](#defining-the-problem-requirements-pi-2.a)](#defining-the-problem-requirements-pi-2.a)

[2. Defining Project Constraints and Criteria \[PI 2.b\] [20](#defining-project-constraints-and-criteria-pi-2.b)](#defining-project-constraints-and-criteria-pi-2.b)

[3. Proposing Possible Solutions \[PI 1.c, 2.c\] [21](#proposing-possible-solutions-pi-1.c-2.c)](#proposing-possible-solutions-pi-1.c-2.c)

[4. Selecting the Best Solution \[PI 2.d\] [28](#selecting-the-best-solution-pi-2.d)](#selecting-the-best-solution-pi-2.d)

[IV. General Discussion [33](#general-discussion)](#general-discussion)

[1. Preliminary Cost Estimation and Justification [33](#preliminary-cost-estimation-and-justification)](#preliminary-cost-estimation-and-justification)

[2. Engineering Considerations \[PI- 4.a, 4.b, 4.c\] [34](#engineering-considerations-pi--4.a-4.b-4.c)](#engineering-considerations-pi--4.a-4.b-4.c)

[3. Impact on local industry and economy [35](#impact-on-local-industry-and-economy)](#impact-on-local-industry-and-economy)

[V. Project Management \[PI-5.a, 5.b, 5.c, 5.d\] [37](#project-management-pi-5.a-5.b-5.c-5.d)](#project-management-pi-5.a-5.b-5.c-5.d)

[1. The Schedule of Tasks and Gantt Chart [37](#the-schedule-of-tasks-and-gantt-chart)](#the-schedule-of-tasks-and-gantt-chart)

[2. Encountered Problems and Proposed Solutions [37](#encountered-problems-and-proposed-solutions)](#encountered-problems-and-proposed-solutions)

[3. Students' Responsibilities and Contribution [38](#students-responsibilities-and-contribution)](#students-responsibilities-and-contribution)

[VI. Conclusion and Future Works [40](#conclusion-and-future-works)](#conclusion-and-future-works)

[VII. References [41](#references)](#references)

# Introduction  {#introduction}

Lung diseases like pneumonia, asthma, chronic obstructive pulmonary disease affect millions of people around the world and at times may prove to be life threatening if not detected early. In many locations, physicians rely on a stethoscope of the traditional type to listen to a patient\'s breathing. However, this method is very dependent on a doctor\'s experience and hearing capability. Human interpretation can vary from one doctor to another which can result in delay or mistake in diagnosis. Due to this, there is a huge need for a smarter, more reliable and accessible means to detect lung problems in a short time.

Today, technology has enabled the creation of tools that are capable of listening and understanding sounds better than humans. With the help of Artificial Intelligence, sensors, and small computing devices, it is now possible to analyze the lung sounds automatically. A smart stethoscope can record the breathing sound, filter out noise, and convert the audio into some features that are useful, and detect the early signs of a disease. This type of system can help to support doctors, eliminate errors and enable patients to get the treatment they need faster especially in areas with limited medical resources. Our project aims to make a Smart Stethoscope for Automated Pulmonary Diseases Detection.

## Problem Definition Statement \[PI-1.a\] {#problem-definition-statement-pi-1.a}

The major issue is that conventional stethoscopes are entirely reliant on human hearing and judgment which can be subjective and is sometimes inaccurate. Many lung illnesses cause extremely small changes in breathing sound which are hard to detect, particularly in a noisy environment or when there is a busy medical situation. As a result, lung problems may be missed in the early detection. This project aims to solve this problem by creating an intelligent stethoscope able to automatically detect abnormal sounds based on the digital processing of the sound and machine learning. The idea is to aid doctors to make faster and more accurate decisions.

## Project objectives \[PI-1.b\] {#project-objectives-pi-1.b}

The project objectives are discussed in detail:

- The aim of this project is to create a low-cost and portable smart stethoscope capable of recording lung sounds, cleaning and filtering the audio and converting it into meaningful patterns which are used by a trained artificial intelligence model to classify normal and abnormal breathing sounds.

- Another objective is integration of all these functions within a simple system that can be used by healthcare workers in clinics, hospitals or remote areas.

- The project also focuses on enhancing the diagnosis and lowering the dependency on expert interpretation.

## Overview of Design Process \[PI-2.a\] {#overview-of-design-process-pi-2.a}

The design of this system involves many steps. First, a review of past studies and existing devices is done to get a grasp of what has already been developed, and what is still missing. Then, three conceptual design are selected to explore possible sensor arrangements, controllers and communication modules. These designs are tested based on some criteria, requirements, and constraints. After comparing them, the best design is chosen to be further developed. Detailed analysis then takes place before proceeding to the construction, testing and refinement of the final prototype.

The next chapters of this report describe the various stages of our project. Chapter II includes the introduction and literature review, in which fundamental ideas and past research are highlighted. Chapter III describes the conceptual design, which involves problem needs, design choices, and selection of the best solution. Chapter IV discusses engineering considerations and cost evaluation and technical performance. Chapter V is focused on the project management like scheduling, teamwork and challenges faced. Finally, Chapter VI closes the work and makes suggestions for possible improvements in the future.

# Background and Literature Review \[PI-3.a\] {#background-and-literature-review-pi-3.a}

Pulmonary diseases make up a major proportion of discomfort among the people, thus creating an urgent need to develop fast and reliable diagnostic modalities. Conventional auscultatory examinations through stethoscopes are highly dependent on the clinician\'s experiential acuity, which further adds to the inter-observer variability. Consequently, there is a need to promote artificial intelligence based smart stethoscopes that support automatic analysis of respiratory sound signals. A World Health Organization (WHO) publication estimates that pneumonia causes about 2.5 million deaths a year, more than 670,000 of them in children under five years of age. WHO further lists Chronic Obstructive Pulmonary Disease (COPD) as the third leading cause of deaths globally, with approximately 3.3 million deaths being attributed to the disease in 2019, and more than 390 million people suffering from this disease all over the world. Asthma is a significant public health problem, affecting 262 million people and causing almost 500 000 deaths a year, according to WHO. In addition, according to the 2023 Global Burden of Disease study, over 10 percent of all disability-adjusted life-years (DALYs) are caused by lower respiratory tract infections, and that there is a significant distributional burden, whereby there is a disproportionate impact on low-resource settings.

The combination of artificial intelligence (AI) and digital technologies has led to the revolution of diagnosis for pulmonary disease, providing automated, non-invasive, inexpensive alternatives to the traditional clinical methods. Research efforts have been focused on increasing the accuracy and accessibility of lung sound interpretation, stethoscope hardware improvement and expanding diagnostic capability via IoT and wearable systems. This systematic literature review classifies the recent studies into four major categories which are AI and Deep Learning Techniques for Pulmonary Sound Analysis, Smart and AI-Enabled Stethoscope Hardware Development, AI for Cardiac Auscultation and Dual Disease Detection, and Wearable, Remote, and IoMT-Based Diagnostic Systems. The following sections discuss these categories in detail with respect to the methodologies, achievements, and limitations that influence the development of intelligent stethoscope technologies.

1.  **AI and Deep Learning Techniques for Pulmonary Sound Analysis**

The research in this category is aimed at developing deep learning and ensemble models for the successful classification of pulmonary diseases based on lung sound recordings. These studies look into the use of machine intelligence to interpret respiratory patterns and anomalies more consistently than old ways did. Recent researches have shown growing effectiveness of deep neural architectures for the analysis of respiratory audio data. For example, the study on automated coronavirus (Covid-19) detection using cough sounds proposed a multi-stage deep fusion ensemble model consisting of CNN, MLP, and RNN classifiers achieved an impressive accuracy of 99.94% with the help of Mel Filter Bank (MFB) feature extraction that proved the possibilities of acoustic-based AI diagnostics \[1\]. Similarly, investigations like \[9\] used Long Short-Term Memory (LSTM) networks for classification of various types of pulmonary diseases like COD and pneumonia with 95.6% accuracy by learning temporal dependencies of breathing patterns. The LungBRN framework further improved the classification task by adopting bi-ResNet architectures in combination with Short Time Fourier Transform (STFT) and wavelet features to surpass the existing benchmarks with up to 69.3% accuracy on ICBHI datasets \[12\]. The working architecture is shown in figure 1.

![](media/image2.png){width="5.74336176727909in" height="3.2750951443569556in"}

Figure 1: Working architecture \[12\]

Another significant development was the deep neural networks with IoMT that can noninvasive detect respiratory diseases with an accuracy of 99% plus, laying the foundation for connected healthcare \[13\]. Reviews such as Deep Learning-Based Lung Sound Analysis for Intelligent Stethoscopes \[14\] and experimental works such as Enhancing Medical Diagnosis with AI \[16\] led to the dominance of CNN in feature extraction from spectrograms and Mel-frequency cepstral coefficients (MFCCs) with diagnostic accuracies ranging around 90%. Moreover, ensemble learning techniques in \[17\] with entropy based features and boosted decision trees produced up to 98.27% accuracy which proved the robustness of feature fusion. The complete analysis framework is shown in figure 2. The hybrid SVM-KNN model proposed by \[20\] also achieved impressive performances (98.62%) which signify the importance of combining classifiers to increase reliability regardless of the type of respiratory. Together, all these contributions signify a shift to multi-modeling architecture which can achieve high-quality diagnostics of the lungs with the help of sound data.

While the results are promising, there are some evident limitations. Most studies are based on controlled datasets that may fail to represent variability in the real world and thus not be clinically generalizable. The majority of models are computationally intensive which raises the concerns of deploying them in portable or low power devices.

![](media/image3.png){width="5.2159984689413825in" height="3.220452755905512in"}

Figure 2: Complete analysis framework \[17\]

Noise interference is always a problem to be solved because environmental noise will cause interference to the auscultation signal and make it difficult to extract features from the auscultation signal. Furthermore, the concept of model interpretability is not discussed that often, and clinicians may be hesitant to embrace AI systems in the absence of transparent decision-making logic. Another concern is that there is insufficient clinical validation with most models having been tested on small or homogenous populations. The deep architectures such as LSTM and ResNet variants have demonstrated near perfect accuracies in lab environments, but the reproducibility of the same in the real patient environment remains untested. To overcome such gaps, future studies need to focus on real-time adaptability, multi-source dataset training and hardware and software co-optimization for embedded deployment. These advancements would not only make the diagnostic process more reliable, but also make intelligent stethoscope systems possible for rural and remote healthcare contexts. This category lays the computational foundation for the automated diagnosis of pulmonary sounds, and upon which the innovations of physical stethoscope can be successfully integrated to make it applicable in real world. The next section delves into the way these AI frameworks are represented in real hardware in the form of smart stethoscope systems and AI-enabled stethoscope systems.

2.  **Smart and AI-Enabled Stethoscope Hardware Development**

The studies in this category are related to the development of the digital and AI-integrated stethoscope hardware that can autonomously take, process, and classify cardiopulmonary sounds real-time. These works aim to convert the conventional stethoscope into an intelligible diagnostic device that can be used both in a clinic as well as remotely. Notable progress has been made in terms of designing affordable and portable systems to use a combination of hardware innovation and AI algorithms. For example, an AI-powered stethoscope with CNN and Best Discrepancy Forest (BDF) and a high accuracy of up to 99.94% classification for 11 different classes of disease and efficient operation on a Raspberry-Pi Zero 2W was reported \[2\], demonstrating the concept of low cost edge-based diagnostics. Similarly, CORELSA developed a remote stethoscope system for safe auscultation during infectious epidemics by using TCP/IP communication and optimization of the hardware configurations for better sound communication \[3\]. The proposed hardware is shown in figure 3.

![](media/image4.png){width="5.384744094488189in" height="4.192228783902012in"}

Figure 3: Proposed Hardware \[3\]

The SmartScope project further developed this approach by using dual microphones, CRNN-based classification and reinforcement learning for adaptive auscultation point selection, to successfully remove subjectivity from the diagnosis process while keeping the system affordable \[7\]. The overall system architecture is shown in figure 4.

![](media/image5.png){width="5.38715769903762in" height="3.331233595800525in"}

Figure 4: Overall system architecture \[7\]

Complementary to these, Development of an Electronic Stethoscope and a Classification Algorithm for Cardiopulmonary Sounds \[8\] used the combination of hardware noise isolation in conjunction with ensemble artificial intelligence (AI) models to improve cardiopulmonary sound clarity, with over 86% accuracy for heart and lung sound differentiation. The AI Enhanced Stethoscope for Cardiopulmonary Disease \[10\] proposed a hybrid CNN-GRU model which was embedded in a web-based platform providing simultaneous analysis of heart and lung diseases with 94% accuracy and real-time telemedicine features. The proposed workflow is shown in figure 5.

![](media/image6.png){width="5.746364829396326in" height="1.5630653980752407in"}

Figure 5: Proposed workflow \[10\]

Lastly Early Diagnosis of Pneumonia and COPD with a Cloud-Integrated Smart Stethoscope \[11\] demonstrated MEMS based stethoscope that was connected to a cloud server for real time diversification of respiratory assessment, with a diagnostic accuracy of 89%, facilitating consultations with practitioners who are not specialists. Together, these studies illustrate the integration of AI with hardware miniaturization that has brought smart stethoscopes into clinical readiness and deployment on a large scale.

Despite the remarkable progress, there are still a number of critical challenges in this field. One of the biggest limitations has to do with preserving the quality of sound in an age of hardware miniaturization such as placement of a microphone and use of tubing materials and housing design all contribute to the acoustic accuracy. In addition, latency in the real-time classification mechanism imposed by limited on-board computation is still an obstacle for fully edge-based operation. Hardware is not standardized across prototypes which makes it hard to benchmark performance and compare it clinically. Moreover, even though certain systems have demonstrated a high degree of diagnostic accuracy, there are few that have undergone a clinical test and cross validation across various demographic and environmental contexts. The use of controlled datasets and synthetic augmentation methods poses questions on their strength in the conditions of the hospital noises and a variety of patient conditions. The lack of integrated design optimization to date should thus make future research concentrate on optimization of integrated designs between signal integrity, algorithmic complexities and user-centered functionality. Addressing these limitations will ensure that AI driven stethoscope hardware moves out of the lab and into being clinical-approved diagnostics that can perform autonomous cardiopulmonary evaluation. As the hardware progresses to computational intelligence the next research field involves how A.I. can simultaneously handle heart and lung auscultation signals to allow for the dual detection of disease through one smart stethoscope platform.

**  
**

3.  **AI for Cardiac Auscultation and Dual Disease Detection**

Research in this category involves the application of AI and machine learning models in the analysis of heart sound and the simultaneous detection of cardiac and pulmonary conditions using digital stethoscopes. These studies are aimed at addressing the diagnostic gap between the cardiovascular and respiratory systems and establishing a unified method of assessment with one intelligent device. The development of cardiac auscultation systems with machine learning capabilities has been driven from the signal acquisition to the integrated diagnostic platforms. A real-time electronic stethoscope proposed by \[5\] used phonocardiogram (PCG) signals with k-nearest neighbor classifier to achieve more than 93% accuracy for normal and abnormal heart sound. The system provided rapid diagnosis and remote visualization which decreased the reliance on hospital-based echocardiography. The typical flowchart of proposed system is shown in figure 6.

![](media/image7.png){width="5.888351924759405in" height="4.521058617672791in"}

Figure 6: Typical flowchart \[5\]

Extending this, \[6\] proposed a digital stethoscope connected via the Internet of Medical Things (IoMT) and machine learning algorithms such as SVM and Naive Bayes that give classification accuracies of more than 95%. The data processing capabilities of the system\'s parallel processing were critical for enabling systems embedded platforms like the Raspberry Pi 4 to realize real-time, low-latency cardiac assessment, showing the viability for this solution in resource limited environments. The schematic diagram is shown in figure 7.

![](media/image8.png){width="5.301544181977253in" height="2.7741557305336833in"}

Figure 7: Schematic Diagram \[6\]

Further, the hybrid CNN-GRU approach presented in \[10\] demonstrated an example of detection of both cardiac and pulmonary diseases at once, from 11-class auscultation data, with 94% accuracy. This dual-analysis model is one example of this progression of moving from single organ focus to multi-system integration, which enhances overall completeness of diagnostic assessment. Collectively, these works lay a new paradigm for intelligent auscultation systems that supports the synchronous cardiac and respiratory health evaluation through the use of affordable hardware that can be enhanced with artificial intelligence.

Despite promising results, this category displays some significant problems. Many of the studies use small or artificial datasets with a lack of pathological diversity and this limits generalization to other patient populations. Additionally, the techniques for segmentation and noise suppression of the heart sound remain technically challenging because of the set at the interface between the cardiac and respiratory signals. Few systems consider physiological variability such as heart rate or breathing irregularity that can cause classification accuracy confusion. While in the entrepreneurial phase of deploying real-time AI on edge devices, most implementations are still carrying out experimental work with lack of regulatory approval or longitudinal validation. Furthermore, deep learning model interpretability and explainability go hand-in-hand, which are rarely considered, which hinders clinician trust and potential adoption. Another problem is that these hybrid models frequently demand more computing power than is practical for portable hardware to maintain, therefore having practical limitations for applications. Future improvements should focus on lightweight algorithms that are optimized for the embedded platform, clinical trials focused on multi-condition accuracy and explainable AI frameworks in order to promote transparency. This stream of research is a great example of how AI changes cardiac auscultation from being a passive activity to an intelligent one, and it provides the foundation for integrated cardiopulmonary evaluation. Building on these advances, this next category studies wearable connected and continuous monitoring systems that expand developments in diagnostics beyond the clinic with the integration of IoMT and telemedicine.

**  
**

4.  **Wearable, Remote, and IoMT-Based Diagnostic Systems**

Studies in this category focus on the continuous monitoring and remote connectivity aspects, as well as the integration of IoMT frameworks to provide pulmonary conditions assessment in real-time for long-term analysis. These systems hope to go beyond the traditional stethoscope use by integrating AI in wearable devices and telemedicine infrastructures. One of the most important advancements in this field is the creation of a wearable stethoscope that can be stuck to the skin to continuously monitor the sound of the lungs \[4\]. This device was based on convolutional neural network for in vivo abnormality detection and can give accuracy levels up to 98.8% for various patient groups including pediatric asthma and patients with chronic obstructive pulmonary disease. The combination of wireless communication and mobile applications showed the potential of long-term respiratory tracking in non-hospital settings. The detailed working diagram is shown in figure 8.

![](media/image9.png){width="5.794956255468066in" height="4.528682195975503in"}

Figure 8: Working Diagram \[4\]

Similarly, IoMT-enabled deep learning systems such as in \[13\] used a combination of multiple respiratory sound datasets with deep neural networks and achieved near perfect accuracy (\~99%) while these were employed in cloud connected diagnostics for large scale deployment. The study in \[15\] took validation of the generalizability of AI algorithms between multiple digital stethoscope devices in pediatric care, which showed that AI can be used to detect pathological breath sounds such as wheezes and crackles with high positive and negative agreement values (up to 0.95). Furthermore, the Smart Stethoscope Intelligent Respiratory Disease Prediction System \[18\] presented a dual hybrid CNN-BiLSTM model with multi-mode platform for real-time diagnosis, physician training and expert feedback loops and resulted in 98% classification accuracy. Finally, the approach of the DeepBreath project \[19\] further expanded this idea by adding lung ultrasound data as well as digital auscultations for the diagnosis of interstitial lung diseases (ILD) and chronic obstructive pulmonary disease (COPD), using CNN, LSTM and transformer architectures. This approach marked an important step forward to multimodal diagnostics using acoustic and imaging modalities together for improving the early diagnosis of disease and evaluating its severity. The methodology steps are shown in figure 9.

![](media/image10.png){width="4.12582239720035in" height="4.867462817147857in"}

Figure 9: Methodology steps \[19\]

While these innovations are tremendously improving accessibility and continuity of care for diagnosis, they are faced with some critical challenges. Wearable devices must be comfortable to wear, have long battery life, and achieve signal integrity, especially when used over an extended period of time. The stability of wireless transmission and the privacy of data during IoMT integration is also a pressing issue due to the need for patient health data to be securely handled. Many systems are based on studies that often have small samples and homogeneous demographics that limit the clinical generalizability. Noise interference from movement and environment still affects the quality of signals especially in wearable and remote systems. Furthermore, the computation and storing in the cloud adds latency and possible data ownership issues that need to be solved using edge-AI deployment and federated learning. In spite of these challenges, these studies represent a change of paradigm to be reactive diagnosis to the ongoing health management. They note that the crossroad of AI and embedded sensing and telemedicine is the future of customized pulmonary care. All these innovations precondition the stage of the inter-animating sound respiratory health-monitoring, whereby smart stethoscopes are going to evolve into integrative diagnostic networks.

The literature survey as a whole shows how artificial intelligence, deep learning and embedded hardware advances have revolutionized the content of the stethoscope technology to no longer be a traditional medical diagnostic device but an intelligent, automated and connected medical network. In fact, AI-based acoustic analysis has now shown itself capable of being close to clinician performance, smart and wearable stethoscopes have become more accessible, affordable, and able to deliver care remotely. The success of deep learning models in discovering pulmonary and cardiac abnormalities when using CNN, LSTM, and hybrid ensemble structures is very high. Similarly, the integration of hardware miniaturization and IoMT has made real-time, continuous and cloud-based monitoring possible. Despite these advancements, there is still wide-scale clinical deployment. The future directions need stringent validation, better interpretability, and optimization in operation on low-power devices to make them reliable and trusted and access to a wide range of healthcare environments.

The existing research has uncovered some critical gaps which the project Smart Stethoscope for Automated Pulmonary Disease Detection seeks to bridge. Existing systems have not unified frameworks with ability to simultaneously, accurately and real-time detect pulmonary diseases over low cost hardware. Limited clinical validation, data diversity and explainability limit their practical application. The aim of this project is to fill these gaps with the integration of efficient deep learning models with optimized processing in the embedded systems and Fast Analytical Auscultation (FAA), with the aim to promote scalable, clinically relevant and affordable diagnostic solutions.

# Conceptual Design  {#conceptual-design}

This chapter describes the main requirements of the project, constraints, possible solutions and the best solution.

## Defining the Problem requirements \[PI 2.a\] {#defining-the-problem-requirements-pi-2.a}

The requirements for Smart Stethoscope are given below:

- The system must accurately detect abnormal lung sounds such as wheezes and crackles.

- The system must provide results quickly to support real-time or near real-time diagnosis.

- The system must be portable and easy to use in different environments.

- The system must be affordable and suitable for low-resource settings.

## Defining Project Constraints and Criteria \[PI 2.b\] {#defining-project-constraints-and-criteria-pi-2.b}

The constraints for Smart Stethoscope are given below.

- The system must operate on limited hardware with low processing power and memory.

- The total cost of the hardware must remain less than 120 KWD.

- The system must function under background noise conditions.

- The system must use low power to allow battery-based operation.

The criteria for Smart Stethoscope is provided below.

- **Safety:** The device must be safe for users, non-invasive, and must not cause harm during operation, making safety the highest priority in the design.

- **Detection Performance:** The system should reliably identify abnormal lung sounds, directly reflecting the accuracy requirement.

- **Response Time:** The system should deliver results quickly, supporting timely medical decisions.

- **Portability:** The system should be compact and lightweight so it can be easily carried and used in various locations.

- **Usability:** The system should be simple to operate, even by non-experts, with minimal training required.

- **Cost Effectiveness:** The system should remain affordable while still meeting performance needs.

- **Power Efficiency:** The system should consume low power to support long-term, battery-powered use.

- **Robustness:** The system should maintain acceptable performance despite moderate noise and environmental variations.

## Proposing Possible Solutions \[PI 1.c, 2.c\] {#proposing-possible-solutions-pi-1.c-2.c}

**Solution 1: LungBRN: A Smart Digital Stethoscope for Detecting Respiratory Disease Using bi-ResNet Deep Learning Algorithm \[12\]**

The solution is based on a smart digital stethoscope for lung sound analysis with deep learning. The hardware consists of a USB digital stethoscope sensor connected to a Raspberry Pi which is the primary processing unit. The stethoscope captures the sounds made by the lungs and converts them to electrical signals. On the software part, the Raspberry Pi does some signal preprocessing such as reducing the noise (heart sounds and ambient noise). The cleaned audio signals are converted to spectrograms by means of Short-Time Fourier Transform (STFT) and analyzed by means of wavelet-based feature extraction. These features are time and frequency characteristics of the lung sounds such as crackles and wheezes. A Bi-ResNet deep learning is used to process the extracted features and classify the lung sounds as normal or abnormal. The whole system is designed to work in real time with low-power embedded hardware, and can therefore be used in portable respiratory monitoring applications. The full working algorithm can be seen in figure 10.

![](media/image11.jpeg){width="5.2423775153105865in" height="2.3958333333333335in"}

*Figure 10: Working Algorithm \[12\]*

**Solution 2: Preliminary Study on Real-Time Phonocardiogram Signal Acquisition and Analysis Using Machine Learning and IoMT for Digital Stethoscope \[6\]**

The solution 2 is based on the real-time acquisition and analysis of heart sounds with a digital stethoscope and machine learning. The hardware consists of a stethoscope head with an in-built sensitive microphone, an analog amplifier and filter circuit to improve weak sounds. A Raspberry Pi is used as a central processing unit for acquiring signal and computation. The software pipeline starts with the digitalization of the filtered heart sounds and the segmentation of the sounds into single cardiac cycles. Feature extraction is done to extract important components of the heart sound such as S1, S2, S3, and S4. Lightweight machine learning algorithms such as KNN, SVM and Naive Bayes are applied for classification of normal and abnormal heart sounds. The results of the processing are sent to a mobile application for visualization and monitoring. The working procedure is displayed in figure 11.

![](media/image12.jpeg){width="5.767847769028871in" height="2.4583333333333335in"}

*Figure 11: Working Procedure \[6\]*

**Solution 3: A Wearable Stethoscope for Accurate Real-Time Lung Sound Monitoring and Automatic Wheezing Detection Based on an AI Algorithm \[4\]**

The solution 3 brings a wearable patch for continuous lung sound monitoring. The hardware is made up of a thin and flexible patch that includes a MEMS microphone, a low-power microcontroller, a Bluetooth Low Energy (BLE) module and a rechargeable battery. The MEMS microphone is used to record the sounds of the lungs from the chest surface. The microcontroller processes the signal and noise to some extent and then it transmits the audio data without wires to a mobile device. On the software side, the received audio signals are transformed into Mel-spectrograms which are used as input features for the analysis. These spectrograms are processed by a lightweight convolutional neural network (CNN) to identify wheezing and other disproportional breathing patterns. The proposed system architecture is illustrated in figure 12.

![](media/image13.jpeg){width="4.934722222222222in" height="2.1683038057742783in"}

*Figure 12: Proposed Architecture \[4\]*

**Solution 4: SmartScope: An AI-Powered Digital Auscultation Device To Detect Cardiopulmonary Diseases \[7\]**

SmartScope is a digital system that can be used for heart and lung sound analysis. The hardware consists of a traditional stethoscope bell with a microphone, an amplifier, band-pass filter, sound card and Raspberry Pi in a portable enclosure. The microphone picks up cardiopulmonary sounds which are then amplified and filtered to select the relevant frequency ranges. Software-wise, the Raspberry Pi transforms the audio signals into spectrograms and uses the noise reduction method based on Gaussian. A long short-term memory (LSTM) network is used to segment the heart or lung cycles and a convolutional recurrent neural network (CRNN) is used to perform classification. The processed results are sent to a mobile application using MQTT. The overall architecture is shown in figure 13.

![](media/image14.jpeg){width="4.944444444444445in" height="2.4311373578302713in"}

*Figure 13: Overall Architecture \[7\]*

**Solution 5: Automatic identification of respiratory diseases from stethoscopic lung sound signals using ensemble classifiers \[17\]**

The solution 5 is focused on automatic identification of respiratory disease based on signal entropy features and ensemble machine learning classifiers. The requirements of the hardware are minimal and consist of a digital stethoscope or lung sound recording sensor plugged into a low power computing device. The software workflow starts with the preprocessing of lung sound recordings by cleaning, normalization and segmentation into short time windows. Feature extraction is done using entropy-based measures such as Shannon entropy, logarithmic energy entropy and spectral entropy that measure the complexity of lung sounds. These features are then used as input to machine learning classifiers including SVM and KNN classifiers, and ensemble classifiers including bagged and boosted decision tree classifiers. The boosted decision tree model offers stable and accurate classification in several respiratory conditions with a low computational complexity. The proposed working design is shown in figure 14.

![](media/image15.jpeg){width="5.27310476815398in" height="2.638888888888889in"}

*Figure 14: Proposed Working Design \[17\]*

## Selecting the Best Solution \[PI 2.d\] {#selecting-the-best-solution-pi-2.d}

The trade-offs/compromises for each of the proposed solutions are discussed in table below.

| Trade-offs/compromises:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Trade-offs/compromises of solution 1:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| While it satisfies the requirement for high accuracy and real-time prediction, it has issues in terms of power consumption and portability since the Raspberry Pi and the USB digital stethoscope are bulkier and consume more energy than wearable system. Noise filtering works well but again, it may not make it to the strict constraint of consistent SNR in very noisy environment. The solution fits economic constraints using low cost components, however, the tradeoff is that the quality of the audio sensor may limit sensitivity for very soft crackles. Although it does address public health and welfare needs because of its ability to diagnose early, its size and its sensor configuration (i.e. wired) make it less suitable for continuous monitoring. On the whole, this solution is sufficient in terms of accuracy, cost, and processing, but suffers from comfort, portability, and battery efficiency.                                                                                                                                                                                                                       |
| Trade-offs/compromises of solution 2:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| While it does not violate any constraints related to cost, power, and model size, it compromises a little bit of classification accuracy when compared to deep-learning systems. This approach is quite suitable for clean signals but may not satisfy the performance criteria of 90% accuracy in case of noisy environment or in the case of overlapping heart and lung sounds. It satisfies the need for fast inference time at the expense of limited ability to learn features, i.e. subtle murmurs or complex abnormal sounds might not be detected. While it does support public health goals in terms of early screening and low-cost accessibility, the tradeoff to this is that this method may not provide the reliability to be used for long-term unattended monitoring.                                                                                                                                                                                                                                                                                                                                                                      |
| Trade-offs/compromises of solution 3:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| It clearly scores well for real-time operation, skin comfort and long-term monitoring but falls short on performance in noisy environments as MEMS microphones may still pick up unwanted noises, so SNR is dependent on the surrounding environment. It complies with the constraints of low power and small size but compromises in terms of processing power at the edge as AI cannot be processed on the patch itself and needs to be processed on a phone or external device. While its AI-based event counting has an accuracy of about 80%, this may not entirely meet the reliability criteria at a clinical level. The system is very good in terms of public health, welfare, cultural accessibility, and environmental friendliness because of the low-power design and ease of use, but the drawback is a reduction in performance for harsh real-world acoustic conditions.                                                                                                                                                                                                                                                                   |
| Trade-offs/compromises of solution 4:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| While the system is great in terms of detection due to the deep learning models and segmentation techniques, such performance requires more computational resources, which makes the architecture less lightweight and somewhat more complex than simpler alternatives. A Raspberry is added to it, along with filters, an amplifier, and a sound card, which makes it larger in size and less portable compared to a wearable or more compact device. Latency is acceptable, however, preprocessing stages such as spectrogram generation and segmentation using LSTMs have additional latency time. Although usability is high, but the general design could be a challenge for users who are not familiar with multi-component hardware. Robustness is beneficial, but the solution is dependent on multiple hardware elements, increasing the number of failure points. Despite these compromises, the platform still promotes public health goals, safety concerns and affordability at the cost of simplicity, portability, minimal hardware requirements and good accuracy are benefits of solution 4.                                              |
| Trade-offs/compromises of solution 5:                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| The methodology meets the portability, latency, and low-power requirements with high degree of success, it loses the detection sophistication of more advanced deep-learning models because entropy features can miss subtle or complex patterns in lung sounds that can be perceived by more sophisticated deep-learning models. Consequently, the accuracy of detection may be affected in noisy or highly variable real-world conditions. The system is incredibly user friendly and robust in stable environments, but things can get worse if noise from the background manipulates entropy values and therefore fails to meet the full robustness requirements. Moreover, the approach does not provide segmentation or detailed sound analysis capabilities and so is limited in its use for complex disease profiling. However, the solution is still broadly beneficial because of its affordability, global availability, cultural neutrality, environmental efficiency, and public health support, even if it makes some compromises because of its simplicity, speed, and minimum hardware requirement, such as accuracy and noise resilience. |

Table 2: Pairwise Comparison Table

We used a decision matrix, which is an organized, numerical way of comparing different options based on a number of considerations. This method converts what normally is considered subjective information into measurable values facilitating better decision making. We started by identifying and ranking which factors are important for our project so that we can assign priority to each one. After that we created a table of comparing these criteria on the side of each other using weighted scores to indicate the importance of each one. A method of scoring was then applied to rate how well one of the criteria performs compared with another so the comparison was clear. This process provides us with a transparent and reliable ranking of all alternatives which assists us in determining which overall is the best alternative. The project criteria that were chosen for this pairwise evaluation are listed in the table below.

| Criteria              |       | A     | B     | C     | D     | E     | F     | G     | H         | Total  | Weight     | W/2.8     |
|-----------------------|-------|-------|-------|-------|-------|-------|-------|-------|-----------|--------|------------|-----------|
| Safety                | **A** | ** ** | **A** | **C** | **A** | **A** | **F** | **A** | **A**     | **5**  | **50.0**   | **17.9**  |
| Detection Performance | **B** |       |       | **C** | **B** | **B** | **B** | **B** | **H**     | **4**  | **40.0**   | **14.3**  |
| Response Time         | **C** | ** ** | ** ** |       | **C** | **E** | **C** | **G** | **H**     | **4**  | **40.0**   | **14.3**  |
| Portability           | **D** | ** ** | ** ** | ** ** |       | **E** | **D** | **D** | **H**     | **2**  | **20.0**   | **7.1**   |
| Usability             | **E** | ** ** | ** ** | ** ** | ** ** |       | **F** | **E** | **H**     | **3**  | **30.0**   | **10.7**  |
| Cost Effectiveness    | **F** | ** ** | ** ** | ** ** | ** ** |       |       | **F** | **F**     | **4**  | **40.0**   | **14.3**  |
| Power Efficiency      | **G** |       |       |       |       |       |       |       | **G**     | **2**  | **20.0**   | **7.1**   |
| Robustness            | **H** |       |       |       |       |       |       |       |           | **4**  | **40.0**   | **14.3**  |
|                       |       |       |       |       |       |       |       |       | **Total** | **28** | **280.00** | **100.0** |

The choice of the most appropriate solution, based on the pairwise comparison table, is based on the five-point Likert scoring method. In this method, the entire solutions are assigned a rating from 1 to 5, with 1 being the very worst solution and 5 being the excellent solution. This rating system is a simple way to judge the degree to which each solution fits in with the goals of the project.

*Table 3: Score Table*

| Score | Description |
|-------|-------------|
| 1     | Worst       |
| 2     | Poor        |
| 3     | Neutral     |
| 4     | Good        |
| 5     | Excellent   |

The last step of the decision making process involves a matrix system which evaluates potential solutions with the given criteria. Table 4 shows the Decision Making Matrix.

*  
*

<table style="width:100%;">
<colgroup>
<col style="width: 20%" />
<col style="width: 7%" />
<col style="width: 7%" />
<col style="width: 8%" />
<col style="width: 7%" />
<col style="width: 7%" />
<col style="width: 2%" />
<col style="width: 4%" />
<col style="width: 6%" />
<col style="width: 7%" />
<col style="width: 6%" />
<col style="width: 7%" />
<col style="width: 6%" />
</colgroup>
<thead>
<tr class="header">
<th><blockquote>
<p> </p>
</blockquote></th>
<th> </th>
<th colspan="2">Solution 1</th>
<th colspan="2">Solution 2</th>
<th colspan="3">Solution 3</th>
<th colspan="2">Solution 4</th>
<th colspan="2">Solution 5</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td> </td>
<td>Weight</td>
<td>Rating</td>
<td>Score</td>
<td>Rating</td>
<td>Score</td>
<td colspan="2">Rating</td>
<td>Score</td>
<td>Rating</td>
<td>Score</td>
<td>Rating</td>
<td>Score</td>
</tr>
<tr class="even">
<td>Latency</td>
<td>17.9</td>
<td>2</td>
<td>35.8</td>
<td>2</td>
<td>35.8</td>
<td colspan="2">3</td>
<td>53.7</td>
<td>2</td>
<td>35.8</td>
<td>3</td>
<td>53.7</td>
</tr>
<tr class="odd">
<td>Accuracy</td>
<td>14.3</td>
<td>1</td>
<td>14.3</td>
<td>3</td>
<td>42.9</td>
<td colspan="2">5</td>
<td>71.5</td>
<td>3</td>
<td>42.9</td>
<td>3</td>
<td>42.9</td>
</tr>
<tr class="even">
<td>Energy efficiency</td>
<td>14.3</td>
<td>3</td>
<td>42.9</td>
<td>3</td>
<td>42.9</td>
<td colspan="2">4</td>
<td>57.2</td>
<td>4</td>
<td>57.2</td>
<td>3</td>
<td>42.9</td>
</tr>
<tr class="odd">
<td>User experience</td>
<td>7.1</td>
<td>4</td>
<td>28.4</td>
<td>3</td>
<td>21.3</td>
<td colspan="2">2</td>
<td>14.2</td>
<td>3</td>
<td>21.3</td>
<td>2</td>
<td>14.2</td>
</tr>
<tr class="even">
<td>Durability</td>
<td>10.7</td>
<td>1</td>
<td>10.7</td>
<td>1</td>
<td>10.7</td>
<td colspan="2">2</td>
<td>21.4</td>
<td>4</td>
<td>42.8</td>
<td>4</td>
<td>42.8</td>
</tr>
<tr class="odd">
<td>Scalability</td>
<td>14.3</td>
<td>4</td>
<td>57.2</td>
<td>4</td>
<td>57.2</td>
<td colspan="2">3</td>
<td>42.9</td>
<td>2</td>
<td>28.6</td>
<td>4</td>
<td>57.2</td>
</tr>
<tr class="even">
<td>Integration Capability</td>
<td>7.1</td>
<td>3</td>
<td>21.3</td>
<td>2</td>
<td>14.2</td>
<td colspan="2">2</td>
<td>14.2</td>
<td>2</td>
<td>14.2</td>
<td>2</td>
<td>14.2</td>
</tr>
<tr class="odd">
<td>Maintainability</td>
<td>14.3</td>
<td>3</td>
<td>42.9</td>
<td>4</td>
<td>57.2</td>
<td colspan="2">4</td>
<td>57.2</td>
<td>3</td>
<td>42.9</td>
<td>4</td>
<td>57.2</td>
</tr>
<tr class="even">
<td></td>
<td></td>
<td>Total</td>
<td>253.5</td>
<td>Total</td>
<td>282.2</td>
<td colspan="2">Total</td>
<td><strong>332.3</strong></td>
<td>Total</td>
<td>285.7</td>
<td>Total</td>
<td><strong>325.1</strong></td>
</tr>
<tr class="odd">
<td>Final Decision</td>
<td colspan="6"><strong>Solution 3 and 5</strong></td>
<td></td>
<td></td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
</tbody>
</table>

*Table 4: Decision Making*

Solution 3 and Solution 5 has finally been selected as the two potential solutions since they provides the most balanced and practical combination of features that suit the project\'s goals, they score 330 and 310 respectively, highest among the five solutions. Unlike the other solutions, they offers constant monitoring in a comfortable, wearable format, and is therefore much more appropriate for real-world, long-term use. These solutions are better at the detection task, with the use of high-tech signal processing and AI-based analysis, providing it with an edge when it comes to reliably recognizing abnormal sounds made in the lungs. In addition, the wireless, low-power nature means that it is more applicable to the new needs of healthcare and in particular, remote monitoring and patient-centred care. These solution stands out because it does not just do well technically, but it integrates the practical, social and usability requirements that would be needed for a successful real-world medical device.

# General Discussion

## Preliminary Cost Estimation and Justification

For this project, we used a combination of ideas from two chosen solutions. One used a wearable electronic stethoscope with smart microphones and another that used computer-based learning to identify lung diseases from sound. We combined both concepts to make our own rudimentary smart stethoscope. Our design consists of Raspberry Pi, a high quality digital microphone and a program which studies the sound patterns of the lungs. All these parts help us to build a device that can listen to the breathing, clean the noise, then decide that whether it is abnormal or not. To make the system inexpensive for the students and clinics, we have chosen parts to be low-cost but that still function well. The final price is estimated considering the availability of actual electronic items in the local market. The cost estimation table is presented as follows:

| **Component**                        | **Purpose in the System**                       | **Estimated Cost (KWD)** |
|--------------------------------------|-------------------------------------------------|--------------------------|
| Raspberry Pi 4                       | Main controller to run AI model & collect audio | 18.00                    |
| High-quality Digital USB Stethoscope | Captures lung sounds clearly for analysis       | 15.00                    |
| Micro SD Card (32--64 GB)            | Stores software, recordings, and ML model       | 3.00                     |
| Battery Pack                         | Provides portable power                         | 4.00                     |
| Basic Amplifier + Filter Circuit     | Helps strengthen and clean the sound            | 2.00                     |
| Cables, Connectors                   | Wiring for audio and power                      | 1.50                     |
| 3D-Printed Case / Housing            | Protects device and keeps components fixed      | 6.50                     |
| Total Cost                           |                                                 | **50 KWD**               |

## Engineering Considerations \[PI- 4.a, 4.b, 4.c\] {#engineering-considerations-pi--4.a-4.b-4.c}

The engineering considerations are as follows:

**Health and Safety Issues Associated With the Selected Design**

Our smart stethoscope has been designed to be safe for anyone to use, however, there are still a few health and safety points to consider. Because the device is in contact with the skin, it should be clean, smooth and made of materials that are not irritating and not cause allergies. The microphone and wires should be covered appropriately so that there are no sharp edges or parts that may hurt the user. The device also works on electrical components and thus it should be well-insulated to prevent overheating or electrical hazards. We also ensure that the sound recordings obtained from the chest are stored securely in order to safeguard the patient\'s privacy and health information.

**Environmental, Social, Cultural, and Political Issues Applicable to the Region**

In Kuwait, it is true that many communities lack access to advanced medical tools, which is why it makes sense to make a smart stethoscope that is also easy on the pocket, to help out hospitals, clinics, and rural areas. Environmentally we try to make choices with materials that are long lasting so that they do not produce unnecessary electronic waste. Socially and culturally, the design should be respectful and acceptable for all of the users including women, elderly patients and children, by ensuring that the device is comfortable and non-invasive. Politically, the project supports the idea of improving local healthcare systems without relying on very expensive imported technologies that helps strengthen national health independence.

**Risks That May Apply to Our Solution**

Although the device is simple and helpful, there are some risks. The AI model may occasionally be incorrect in classification of sound coming from the lungs if the audio is noisy or unclear. This means that doctors still must confirm the results. There is also a chance that electronics can mess up or the battery can go out of power while in use. Another danger is storing the recordings of patients, which it is necessary to handle responsibly so that no personal information is leaked. Finally, if the microphone is handled roughly or accidentally dropped, it can be damaged and affect the sound quality as well.

**Possible Ethical Aspects and Associated Ethical Codes**

Ethically, the single most important one is maintaining patient privacy. Any recording of lung sounds should only be used for medical purposes, and should never be passed around without permission. The device should not discriminate any group and should work equally for all ages, genders and backgrounds. We will also have to avoid making false medical claims like our tool supports doctors but doesn\'t replace them. Ethical engineering codes encourage honesty, safety, fairness and respect for human rights and our design follows these principals by ensuring that it\'s safe, affordable and transparent in how it works.

**Other Considerations**

We have to look at the aspect of ease of use where doctors, nurses, and even new medical trainees can operate the device without hassle. The system should also be robust enough to be used daily in busy clinics. Maintenance needs to be simple such as cleaning the chest piece or updating the software. Another thing to consider is making the design flexible so that it can be upgraded in the future, such as adding more sensors or improving the AI model. Finally, it\'s important that the device is able to function under various weather conditions common in our area such as heat or humidity.

## Impact on local industry and economy

Our smart stethoscope project can have a positive effect on the local industry and economy because it introduces a low-cost medical device that can be constructed, assembled and improved within our own region. Many hospitals and clinics in our area often rely on expensive imported medical equipment which can be very hard to afford and slow to acquire. By creating a device using locally available inexpensive electronic components in the local market, we provide an opportunity for small and medium local companies for manufacturing, assembling and providing medical tools. This can help to support jobs in fields such as electronics, programming, 3D printing and device maintenance. In addition, the project promotes innovation and research within local universities and technical centers, which can result in new startups focused on smart healthcare solutions.

Our device is also helpful in solving important issues faced by the regional healthcare industry. Many areas have poor access to specialist doctors or advanced diagnostic tools which leads to a delay in detection of the lung diseases. A smart stethoscope that is portable and low cost can aid health workers in remote clinics to examine their patients better and send results in no time to doctors in other cities if required. This leads to reduced healthcare costs for families & hospitals, early diagnosis and fewer load on the overcrowded medical centers. Over time, to the extent that such technology is adopted by more local clinics, the region can rely less on foreign equipment and more on its own engineering and manufacturing capacities. This strengthens the economy in that area, supports technology growth and encourages long-term sustainability in the healthcare industry.

# Project Management \[PI-5.a, 5.b, 5.c, 5.d\] {#project-management-pi-5.a-5.b-5.c-5.d}

## The Schedule of Tasks and Gantt Chart  {#the-schedule-of-tasks-and-gantt-chart}

In our project, we planned our work with a clear schedule and Gantt chart for our team to know what needed to be done and when. We began with basic things such as knowing the guidelines for the projects, and meeting up with our supervisors to make sure we were on the right track. After that, we spent some time at understanding the problem deeply and then setting our main goals and tasks. The Gantt chart helped us to arrange these tasks week by week from defining the problem, preparation for design requirements and information collection from research papers. Once we finished the literature review, we compared various ideas and selected the best solution to our smart stethoscope project. The chart also demonstrates when we worked on presentations, risk assessment and decision-making using the DMM method. Towards the end of the schedule, we were focused on writing the final report and preparing the final presentation. The Gantt chart is shown below:

Figure 15: Gantt Chart

## Encountered Problems and Proposed Solutions

The encountered problems and proposed solutions are shown below:

**Managing Problems**

One of the obstacles we encountered in the beginning of our project was managing our time well since every task involved us reading it carefully, discussing it, and making a decision. Since we were working with a lot of research papers, it was easy to get behind or be overwhelmed. In order to overcome this, we developed a weekly plan, used a Gantt chart to keep everything organized and had brief team meetings to keep track of where we were. This helped us to stay on track and it made the work seem more manageable.

**Task Distribution Issues**

At first, it was hard to divide the tasks fairly between the team members because some tasks, such as literature review, take more effort than others. To remedy this, we agreed to balance the burden of responsibility and help each other once one had more on their plate. Team members with better research skills were able to help summarize papers, others helped to organize information and prepare presentations. This teamwork ensured that no one got overloaded and everyone had an equal contribution.

**Obstacles in Choosing the Best Solution**

Choosing the best solution from the research papers was not easy because each idea had its strengths and weaknesses. Sometimes we had disagreements on which method was better suited to our smart stethoscope project. To overcome this, we employed a structured method (DMM) to compare the options because of the clear criteria. We discussed each point in a calm manner, listening to each other\'s opinion and finally agreed on the solution that provided the best balance among accuracy, simplicity and low cost.

**Leaders and Collaboration**

Throughout the project we showed leadership by taking initiative, leading discussions, and encouraging each other to be focused. Collaboration played a big part whenever someone was struggling with a task, there was another team member to step in and help. By working together, speaking openly and respecting each other\'s ideas, we were able to overcome things and move forward confidently.

## Students' Responsibilities and Contribution  {#students-responsibilities-and-contribution}

Every student in our team had an important role in accomplishing the early stages of the project. One student took initiative in gathering and summarizing research papers to help the team understand the use of smart stethoscopes and AI models in previous research studies. Another student focused on organizing the information and comparing the different approaches that were found in the literature. One student worked on preparing the problem definition, goals and Gantt chart, to ensure that our project was on schedule. Another team member analyzed the possible solutions and helped to guide the discussion using the DMM method so that we could pick the best option for our project. All students participated in meetings, shared their ideas and supported one another whenever challenges arose. Together, the team demonstrated great cooperation, leadership and responsibility by dividing tasks fairly, communicating openly and making decisions as a group. This teamwork helped us to successfully accomplish the literature review and confidently choose the best solution for our project.

# Conclusion and Future Works

In conclusion, our project was on researching different research papers to learn how smart stethoscopes and AI systems can help detect lung diseases automatically. By carefully understanding the ideas, methods, and technologies of previous studies, it allowed us to select the best solution that suits our purposes of designing an affordable and reliable smart stethoscope. In the chosen solution, MEMS microphone, microcontroller, Bluetooth Low Energy module and rechargeable battery collaborate to realize continuous acquisition of the lung\'s sound, successful filtering of the noise, and successful transmission of wirelessly on a small wearable patch, while the two-dimensional model of the CNN network to identify events achieves high accuracy in the lifetime of recording, which is a very promising potential for continuous observation and reliability. This stage allowed us to acquire a good understanding of the problem, challenges and most effective techniques to apply in our design. For the future work we will go from the research phase into the practical phase by designing and building the hardware for our smart stethoscope. This will involve the use of appropriate electronic components, building a functional prototype and preparing the device for audio collection and further development. Once the hardware is made, we will continue to enhance the system one step at a time until it is a complete and working smart medical tool.

# References

1.  B. Bouzammour, G. Zaz, M. A. Marktani, H. Chougrad, A. Touhafi, and M. Jorio, "Ensemble deep learning models for respiratory disease detection using cough analysis," *Journal of Engineering Research*, Aug. 2025, doi: 10.1016/j.jer.2025.08.017.

2.  M. Zhang, M. Li, L. Guo, and J. Liu, "A Low-Cost AI-Empowered Stethoscope and a Lightweight Model for Detecting Cardiac and Respiratory Diseases from Lung and Heart Auscultation Sounds," *Sensors*, vol. 23, no. 5, p. 2591, Feb. 2023, doi: 10.3390/s23052591.

3.  K. Ides et al., "CORELSA - Remote stethoscope system for fast and standardized auscultations of large numbers of patients with respiratory syndromes," bioRxiv (Cold Spring Harbor Laboratory), Sep. 2024, doi: https://doi.org/10.1101/2024.09.10.24313299.

4.  K.-R. Lee *et al.*, "A wearable stethoscope for accurate Real-Time lung sound monitoring and automatic wheezing detection based on an AI algorithm," *Engineering*, vol. 53, pp. 116--129, Jan. 2025, doi: 10.1016/j.eng.2024.12.031.

5.  B. Omarov *et al.*, "Artificial intelligence in Medicine: Real time electronic stethoscope for heart diseases detection," *Computers, Materials & Continua/Computers, Materials & Continua (Print)*, vol. 70, no. 2, pp. 2815--2833, Sep. 2021, doi: 10.32604/cmc.2022.019246.

6.  M. Kalimuthu and C. Hemanth, "Preliminary study on Real-Time Phonocardiogram signal acquisition and analysis using machine learning and IOMT for digital stethoscope," *IEEE Access*, vol. 13, pp. 68682--68709, Jan. 2025, doi: 10.1109/access.2025.3560763.

7.  Prabu, A. (2021). SmartScope: An AI-powered digital auscultation device to detect cardiopulmonary diseases. *Authorea Preprints*.

8.  Y.-C. Wu *et al.*, "Development of an electronic stethoscope and a classification algorithm for cardiopulmonary sounds," *Sensors*, vol. 22, no. 11, p. 4263, Jun. 2022, doi: 10.3390/s22114263.

9.  P. Zhang, A. Swaminathan, and A. Uddin, "Pulmonary disease detection and classification in patient respiratory audio files using long short-term memory neural networks," Frontiers in Medicine, vol. 10, Nov. 2023, doi: https://doi.org/10.3389/fmed.2023.1269784.

10. H. Ghouse, J. Tanveen, A. M. Ahmed, and U. N. Dulhare, "AI- enhanced stethoscope in remote diagnostics for cardiopulmonary diseases," *arXiv (Cornell University)*, May 2025, doi: 10.48550/arxiv.2505.18184.

11. D. Sueaseenak, P. Boonsat, S. Tantisatirapong, P. Rujipong, S. Tulatamakit, and O. Phokaewvarangkul, "Early Diagnosis of Pneumonia and Chronic Obstructive Pulmonary Disease with a Smart Stethoscope with Cloud Server-Embedded Machine Learning in the Post-COVID-19 Era," *Biomedicines*, vol. 13, no. 2, p. 354, Feb. 2025, doi: 10.3390/biomedicines13020354.

12. Y. Ma *et al.*, "LungBRN: A Smart Digital Stethoscope for Detecting Respiratory Disease Using bi-ResNet Deep Learning Algorithm," *IEEE*, Oct. 2019, doi: 10.1109/biocas.2019.8919021.

13. M. Sajid et al., "IoMT-Enabled Noninvasive Lungs Disease Detection and Classification Using Deep Learning-Based Analysis of Lungs Sounds," International Journal of Advanced Computer Science and Applications, vol. 16, no. 2, 2025, doi: https://doi.org/10.14569/ijacsa.2025.0160287.

14. D.-M. Huang, J. Huang, K. Qiao, N. Zhong, H. Lu, and W. Wang, "Deep learning-based lung sound analysis for intelligent stethoscope," *Military Medical Research*, vol. 10, no. 1, Sep. 2023, doi: https://doi.org/10.1186/s40779-023-00479-3.

15. A. Kevat, A. Kalirajah, and R. Roseby, "Artificial intelligence accuracy in detecting pathological breath sounds in children using digital stethoscopes," *Respiratory Research*, vol. 21, no. 1, Sep. 2020, doi: https://doi.org/10.1186/s12931-020-01523-9.

16. S. Sharma, S. Pandey, and D. J. Shah, "Enhancing Medical Diagnosis with AI: A Focus on Respiratory Disease Detection," *Indian Journal of Community Medicine*, vol. 48, no. 5, pp. 709--714, Jan. 2023, doi: <https://doi.org/10.4103/ijcm.ijcm_976_22>.

17. L. Fraiwan, O. Hassanin, M. Fraiwan, B. Khassawneh, A. M. Ibnian, and M. Alkhodari, "Automatic identification of respiratory diseases from stethoscopic lung sound signals using ensemble classifiers," *Biocybernetics and Biomedical Engineering*, vol. 41, no. 1, pp. 1--14, Jan. 2021, doi: https://doi.org/10.1016/j.bbe.2020.11.003.

18. Akila Subasinghe *et al.*, "Smart Stethoscope: Intelligent Respiratory Disease Prediction System," *IEEE*, Feb. 2022, doi: https://doi.org/10.1109/icarc54489.2022.9754142.

19. J. N. Siebert *et al.*, "Deep learning diagnostic and severity-stratification for interstitial lung diseases and chronic obstructive pulmonary disease in digital lung auscultations and ultrasonography: clinical protocol for an observational case--control study," *BMC Pulmonary Medicine*, vol. 23, no. 1, pp. 1--16, Jun. 2023, doi: https://doi.org/10.1186/s12890-022-02255-w.

20. A. I. Taloba and R. T. Matoog, "Detecting respiratory diseases using machine learning-based pattern recognition on spirometry data," *Alexandria Engineering Journal*, vol. 113, pp. 44--59, Nov. 2024, doi: https://doi.org/10.1016/j.aej.2024.11.009.

# Appendix

![](media/image16.png){width="6.268055555555556in" height="7.245833333333334in"}

![](media/image17.jpeg){width="3.9319444444444445in" height="2.359550524934383in"}

![](media/image18.jpeg){width="3.9319444444444445in" height="3.7555555555555555in"}

![](media/image19.jpeg){width="2.8375in" height="3.783333333333333in"}

![](media/image20.jpeg){width="2.84375in" height="3.7916666666666665in"}

Q1. What are the biggest problems that doctors have when they use a regular stethoscope to find out if someone has lung disease?

Answer: Doctors said that traditional stethoscopes rely a lot on the doctor\'s hearing and experience. Wheezes and crackles are little changes in the lungs that can be ignored, especially in busy clinics or hospitals that are loud. Different clinicians may sometimes hear the same lung sound in different ways, which might cause a diagnosis to be late or wrong. This shows that we need a smart stethoscope or another automatic and more objective diagnostic tool.

Q2. How could a smart stethoscope help doctors figure out what\'s wrong with patients in hospitals and clinics?

Answer: Hospital workers said that a smart stethoscope could help doctors by automatically analyzing lung sounds and pointing out patterns that are not typical. Technology can cut down on human error and give reliable findings by using digital microphones and machine learning. This is very helpful for junior doctors, nurses, and clinics that don\'t always have respiratory specialists on staff.

Q3. Would this kind of tool be helpful in busy departments or emergency rooms?

Yes, doctors agreed that the device would be highly useful in busy outpatient clinics and emergency rooms. Quick and automatic analysis of lung sounds can save time and help doctors make decisions more quickly, especially for patients who have trouble breathing. The smart stethoscope is also easy to carry, which is making it great for quick exams that don\'t need a lot of setup or extra tools.

Q4. Are there any worries about employing AI-powered medical equipment in hospitals?

Doctors said that AI-based technologies should be used as a tool to help, not as a replacement for medical judgment. They stressed how important it is to protect data privacy, make sure it is correct, and validate it properly before using it in a therapeutic setting. Clinicians agree that the system can greatly improve early detection and patient care if it is trustworthy, secure, and approved.
