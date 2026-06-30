\# Smart Glasses for the Visually Impaired 👓🤖



An AI-powered wearable assistive technology designed to empower visually impaired individuals by providing real-time environmental awareness through audio feedback. The system processes multiple computer vision tasks simultaneously on an edge device.



\---



\## 🚀 Features



\*   \*\*Currency Detection:\*\* Real-time identification of Egyptian Currency banknotes under various angles and lighting conditions.

\*   \*\*Face Recognition:\*\* Identifies nearby people and announces their names if they are pre-registered; otherwise, alerts the user that an "Unknown" person is nearby.

\*   \*\*Object Detection:\*\* Detects common everyday obstacles and items in the user's path to ensure safe navigation.

\*   \*\*Text Recognition (OCR):\*\* Reads out loud printed text and signs from the surroundings.

\*   \*\*Offline-First \& Edge-Based:\*\* The entire processing pipeline runs fully on the device without requiring an active internet connection (internet is only required during initial setup).

\*   \*\*Optimized Audio Feedback:\*\* Converts visual predictions into concise, intuitive speech output to avoid cognitive overload.



\---



\## 🛠️ System Architecture \& Tech Stack



The system integrates a lightweight camera mounted on the glasses with a portable processing unit, leveraging optimized deep learning pipelines for low latency.



\*   \*\*Frameworks \& Libraries:\*\* OpenCV, PyTorch / TensorFlow Lite

\*   \*\*Object \& Currency Detection:\*\* YOLO Architecture (Optimized for real-time inference)

\*   \*\*Deployment Target:\*\* Embedded Linux / Edge Computing Device (e.g., Raspberry Pi 4)

\*   \*\*Audio Pipeline:\*\* Text-to-Speech (TTS) engine optimized for embedded systems



\---



\## 📈 Technical Challenges \& Lessons Learned



Developing this assistive device came with critical engineering trade-offs and milestones:

\*   \*\*Latency vs. Accuracy:\*\* Balanced model size and inference speeds using lightweight architectures to ensure immediate audio feedback for the user.

\*   \*\*Resource Constraints:\*\* Optimized heavy deep learning models through quantization and efficient pipeline threading to run smoothly on edge hardware.

\*   \*\*Dataset Engineering:\*\* Built and curated custom datasets for specialized tasks like Egyptian currency detection and robust facial recognition boundaries.



\---



\## ⚠️ Current Limitations \& Future Work



While the prototype is fully functional, we are looking forward to expanding its capabilities:



\### Current Scope

\*   Optimized exclusively for Egyptian Currency banknotes.

\*   Optimal detection range is restricted to close-to-medium proximity.

\*   Performance may degrade in severe low-light conditions.



\### Future Roadmap

\*   \[ ] Expand support for multi-currency detection.

\*   \[ ] Integrate Infrared (IR) or Night-Vision sensors to enhance low-light recognition.

\*   \[ ] Build a companion mobile app for dynamic, on-the-go face registration via cloud syncing.



\---



\## 👥 Team Members



\*   Mahmoud Samir abdelmaqsoud ali 

\*   Samy Salah Noureldean

\*   Mohamed khaled Mohamed

\*   Ebrahim Mahmoud Mohamed

\*   Amr khaled Ahmed

\*   Mariam Youssef Samir

\*Special thanks to our graduation project advisors for their guidance and support.\*

