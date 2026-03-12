import cv2
import cv2.aruco as aruco

cap = cv2.VideoCapture(0)

aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
parameters = aruco.DetectorParameters()

while True:

    ret, frame = cap.read()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    corners, ids, rejected = aruco.detectMarkers(
        gray,
        aruco_dict,
        parameters=parameters
    )

    if ids is not None:

        aruco.drawDetectedMarkers(frame, corners, ids)

        for corner in corners:

            pts = corner[0].astype(int)

            center_x = int(pts[:,0].mean())
            center_y = int(pts[:,1].mean())

            cv2.circle(frame,(center_x,center_y),40,(0,255,0),-1)

            cv2.putText(
                frame,
                "AR Object",
                (center_x-50,center_y-50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0,255,0),
                2
            )

    cv2.imshow("AR Marker Tracking",frame)

    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()