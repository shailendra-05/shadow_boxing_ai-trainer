import mediapipe as mp
import cv2 
import numpy as np
import csv
import torch
from torch import nn
import os
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from torch.utils.data import  TensorDataset,DataLoader

#creating csv files for trainign model

#mediapipe utils
mp_drawing = mp.solutions.drawing_utils
mp_model = mp.solutions.pose

#function for calculating angles
def calculate_angles(a,b,c):
    a =np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1] -b[1],c[0]-b[0]) - np.arctan2(a[1] -b[1],a[0] -b[0])
    angle = np.abs(radians * 180.0/np.pi)
    if angle >180:
        angle = 360 -angle
    return angle

file_name = "shadow_boxing_data2.csv"
with open(file_name, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([

    "left_elbow_a",
    "right_elbow_a",
    "left_shoulder_a",
    "right_shoulder_a",
    "left_knee_a",
    "right_knee_a",
    "left_wrist_a",
    "right_wrist_a",
    "left_ankle_a",
    "right_ankle_a",
    "left_hip_a",
    "right_hip_a",
    "label"

    ])
f = open(file_name,mode ="a",newline="")
writer =csv.writer(f)
#dataset path
dataset_path = r"D:\dataset_boxing"
with mp_model.Pose(min_detection_confidence =0.5,min_tracking_confidence = 0.5) as pose :
    for label in os.listdir(dataset_path):
        label_path =os.path.join(dataset_path,label)
        if not os.path.isdir(label_path):
            continue
        print(f"processing class :{label}")
        #loop videos
        for video_file in os.listdir(label_path):
            video_path =os.path.join(label_path,video_file)
            cap =cv2.VideoCapture(video_path)
            frame_count = 0


# label = input("Enter action(jab/cross/hook): ")
# #taking input for frame's
# file = input("Write the address of the videos or zero to use your cam " )
# if file == "0":
#     cap =cv2.VideoCapture(0)
# else:
#     cap = cv2.VideoCapture(file)
            while cap.isOpened():
                ret,frame =cap.read()
                if not ret:
                    break
                #recolor image to rgb
                image = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                #make detections 
                results =pose.process(image)
                #recolor back to bgr
                image.flags.writeable = True
                image = cv2.cvtColor(image,cv2.COLOR_RGB2BGR)
                #extract Landmarks (Joints)
                try :
                    if results.pose_landmarks:
                        landmarks = results.pose_landmarks.landmark
                        points = ["LEFT_SHOULDER","RIGHT_SHOULDER","LEFT_ELBOW",
                                  "RIGHT_ELBOW","LEFT_WRIST","RIGHT_WRIST",
                                  "LEFT_HIP","RIGHT_HIP","LEFT_KNEE","RIGHT_KNEE",
                                  "LEFT_INDEX","RIGHT_INDEX","LEFT_ANKLE","RIGHT_ANKLE",
                                  "LEFT_HEEL","RIGHT_HEEL"
                                  ]

                        body_parts = {}
                        for point in points:
                            landmark = landmarks[getattr(mp_model.PoseLandmark,point).value]
                            body_parts[point] = [landmark.x,landmark.y]
                        #retriving angles
                        angles ={}
                        angle_points = {
                            "left_elbow_a" :["LEFT_SHOULDER","LEFT_ELBOW","LEFT_WRIST"],
                            "right_elbow_a" :["RIGHT_SHOULDER","RIGHT_ELBOW","RIGHT_WRIST"],
                            "left_shoulder_a" :["LEFT_ELBOW","LEFT_SHOULDER","LEFT_HIP"],
                            "right_shoulder_a" :["RIGHT_ELBOW","RIGHT_SHOULDER","RIGHT_HIP"],
                            "left_knee_a" : ["LEFT_HIP","LEFT_KNEE","LEFT_ANKLE"],
                            "right_knee_a" :["RIGHT_HIP","RIGHT_KNEE","RIGHT_ANKLE"],
                            "left_wrist_a" : ["LEFT_ELBOW","LEFT_WRIST","LEFT_INDEX"],
                            "right_wrist_a" : ["RIGHT_ELBOW","RIGHT_WRIST","RIGHT_INDEX"],
                            "left_ankle_a" :["LEFT_KNEE","LEFT_ANKLE","LEFT_HEEL"],
                            "right_ankle_a" :["RIGHT_KNEE","RIGHT_ANKLE","RIGHT_HEEL"],
                            "left_hip_a" :["LEFT_SHOULDER","LEFT_HIP","LEFT_KNEE"],#so model was not performing well so we added hip angle as it has significant movemnt in any sort of punch movement
                            "right_hip_a":["RIGHT_SHOULDER","RIGHT_HIP","RIGHT_KNEE"]
                            }
                
                        for angle_name,(p1,p2,p3) in angle_points.items():
                            try :
                                a =body_parts[p1]
                                b= body_parts[p2]
                                c= body_parts[p3]
                                angles[angle_name] = calculate_angles(a,b,c)
                            except:
                                angles[angle_name] =None
                        #visualising angles
                        h,w =image.shape[:2]
                        for angle_name,(p1,p2,p3) in angle_points.items():
                            try:
                                angle =angles[angle_name]
                                if angle is not None:
                                    landmark = body_parts[p2]
                                    cords =tuple(np.multiply(landmark,[w,h]).astype(int))
                                    cv2.putText(
                                        image,str(int(angle)),cords,cv2.FONT_HERSHEY_SIMPLEX,0.5,(100,150,255),2,cv2.LINE_AA)
                            except:
                                pass
                        try:
                            frame_count+=1
                            if frame_count %5==0:
                                row =[
                                    angles["left_elbow_a"],
                                    angles["right_elbow_a"],
                                    angles["left_shoulder_a"],
                                    angles["right_shoulder_a"],
                                    angles["left_knee_a"],
                                    angles["right_knee_a"],
                                    angles["left_wrist_a"],
                                    angles["right_wrist_a"],
                                    angles["left_ankle_a"],
                                    angles["right_ankle_a"],
                                    angles["left_hip_a"],
                                    angles["right_hip_a"],
                                            label]
                                if None not in row:
                                    writer.writerow(row)
                        except:
                            pass
                        
                                
                except Exception as e:
                    print("Error :" ,e)
                mp_drawing.draw_landmarks(image,results.pose_landmarks,mp_model.POSE_CONNECTIONS)

                cv2.imshow("mediapipe cam",image)
                if cv2.waitKey(10) & 0xFF == ord("q"):
                    break
        cap.release()
        cv2.destroyAllWindows()
f.close()
print("Dataset creation complete!")
        
#setting up device agnostic code 
device = "cuda" if torch.cuda.is_available() else "cpu"
#neural model
class PunchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(12,64),
            nn.ReLU(),
            nn.Linear(64,32),
            nn.ReLU()
            
        )
        #classification head
        self.classifier =nn.Linear(32,6)
        #correction head(regression)
        self.regressor = nn.Linear(32,12)
    def forward(self,x):
        x =self.shared(x)
        punch =self.classifier(x)
        correction =self.regressor(x)
        return punch,correction
punchmodel = PunchModel().to(device)
print(punchmodel)
df =pd.read_csv("shadow_boxing_data2.csv")
print(df.head())
df =df.dropna()
X =df.drop("label",axis =1) #angles
y =df["label"] #jab/cross...
encoder = LabelEncoder()
y =encoder.fit_transform(y)
print(encoder.classes_)#["cross","jab",...]
X =X/180.0

#converting to tensor 
X_tensor = torch.tensor(X.values,dtype=torch.float32)
y_tensor = torch.tensor(y,dtype=torch.long)
#spliting dataset
X_train,X_test ,y_train,y_test =train_test_split(X_tensor,y_tensor,random_state=42,test_size=0.1,train_size=0.9)

#creating dataloader
train_dataset = TensorDataset(X_train,y_train)
train_loader = DataLoader(train_dataset,batch_size=32,shuffle=True)
test_dataset = TensorDataset(X_test,y_test)
test_loader = DataLoader(test_dataset,batch_size=32)

loss_fn =nn.CrossEntropyLoss()
optimizier = torch.optim.Adam(params = punchmodel.parameters(),lr =0.0005)#we adjusted lr 3 times 

def training_loop(train_dataloader,loss_fn,optimizer,epochs,model,device=device):
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X_batch,y_batch in train_dataloader:
            X_batch,y_batch =X_batch.to(device),y_batch.to(device)

            y_pred,_ =model(X_batch)
            loss  =loss_fn(y_pred,y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss =loss.item()
        print(f"epoch {epoch+1}/{epochs},loss = {total_loss :4f}")
def testing_loop(test_dataloader,loss_fn,optimizer,model,device=device):
    model.eval()
    correct =0
    total =0 
    with torch.inference_mode():
        for X_batch,y_batch in test_dataloader:
            X_batch,y_batch =X_batch.to(device),y_batch.to(device)
            test_pred,_ =model(X_batch)
            _,predicted =torch.max(test_pred,1)
            total += y_batch.size(0)
            correct +=(predicted == y_batch).sum().item()
    accuracy = 100 *correct/total
    print(f" test accuracy : {accuracy}")

training_loop(loss_fn=loss_fn,optimizer=optimizier,epochs=150,model=punchmodel,train_dataloader=train_loader)
testing_loop(test_dataloader= test_loader,loss_fn=loss_fn,optimizer=optimizier,model=punchmodel)    

#save model
torch.save(punchmodel.state_dict(),"shadow_model.pth")
#save labels
np.save("labels.npy",encoder.classes_)
print("Model  and labels saved")

