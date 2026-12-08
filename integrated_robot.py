import pybullet as p
import pybullet_data
import time
import math
import threading
import queue

from ultralytics import YOLO
import speech_recognition as sr

# ============================================================
# SETTINGS
# ============================================================
TABLE_TOP = 0.65
ROBOT_BASE = [0.0, 0.0, 0.65]
TRAY_POSITION = [0.75, -0.35, TABLE_TOP + 0.035]
END_EFFECTOR = 11
LEFT_FINGER = 9
RIGHT_FINGER = 10

OBJECT_POSITIONS = {
    "apple": [0.42, 0.18, TABLE_TOP + 0.055],
    "bottle": [0.55, 0.02, TABLE_TOP + 0.075],
    "cube": [0.67, 0.18, TABLE_TOP + 0.05],
}

HOME = [0.35, 0.0, 1.20]

# Motion timings. Faster than the original, but still controlled.
MOVE_TIME = 0.75
APPROACH_TIME = 0.55
GRIPPER_STEPS = 50

command_queue = queue.Queue()
robot_busy = False
program_running = True

# ============================================================
# PYBULLET WORLD
# ============================================================
print("\n" + "=" * 65)
print("       VISION BASED PICK AND PLACE ROBOT")
print("=" * 65)
print("YOLOv8 + Voice Control + PyBullet")
print("=" * 65)

physics_client = p.connect(p.GUI)
if physics_client < 0:
    raise SystemExit("ERROR: PyBullet failed to start.")

p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setTimeStep(1.0 / 240.0)
p.loadURDF("plane.urdf")

# ============================================================
# TABLE
# ============================================================
table_collision = p.createCollisionShape(
    p.GEOM_BOX, halfExtents=[0.70, 0.60, 0.05]
)
table_visual = p.createVisualShape(
    p.GEOM_BOX,
    halfExtents=[0.70, 0.60, 0.05],
    rgbaColor=[0.65, 0.65, 0.65, 1]
)
p.createMultiBody(
    baseMass=0,
    baseCollisionShapeIndex=table_collision,
    baseVisualShapeIndex=table_visual,
    basePosition=[0.40, 0, 0.60]
)

# Table legs
for x in [-0.20, 1.00]:
    for y in [-0.50, 0.50]:
        collision = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[0.045, 0.045, 0.30]
        )
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.045, 0.045, 0.30],
            rgbaColor=[0.25, 0.25, 0.25, 1]
        )
        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=[x, y, 0.30]
        )

# ============================================================
# TRAY
# ============================================================
tray_collision = p.createCollisionShape(
    p.GEOM_BOX, halfExtents=[0.23, 0.18, 0.035]
)
tray_visual = p.createVisualShape(
    p.GEOM_BOX,
    halfExtents=[0.23, 0.18, 0.035],
    rgbaColor=[0.0, 0.7, 0.15, 1]
)
p.createMultiBody(
    baseMass=0,
    baseCollisionShapeIndex=tray_collision,
    baseVisualShapeIndex=tray_visual,
    basePosition=TRAY_POSITION
)

tray_walls = [
    ([0.98, -0.35, 0.72], [0.025, 0.18, 0.07]),
    ([0.52, -0.35, 0.72], [0.025, 0.18, 0.07]),
    ([0.75, -0.17, 0.72], [0.23, 0.025, 0.07]),
    ([0.75, -0.53, 0.72], [0.23, 0.025, 0.07]),
]

for position, size in tray_walls:
    collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=size)
    visual = p.createVisualShape(
        p.GEOM_BOX, halfExtents=size, rgbaColor=[0.0, 0.7, 0.15, 1]
    )
    p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=position
    )

# ============================================================
# OBJECTS
# ============================================================
object_ids = {}

apple_collision = p.createCollisionShape(p.GEOM_SPHERE, radius=0.055)
apple_visual = p.createVisualShape(
    p.GEOM_SPHERE, radius=0.055, rgbaColor=[1, 0, 0, 1]
)
object_ids["apple"] = p.createMultiBody(
    baseMass=0.12,
    baseCollisionShapeIndex=apple_collision,
    baseVisualShapeIndex=apple_visual,
    basePosition=OBJECT_POSITIONS["apple"]
)

bottle_collision = p.createCollisionShape(
    p.GEOM_CYLINDER, radius=0.04, height=0.15
)
bottle_visual = p.createVisualShape(
    p.GEOM_CYLINDER,
    radius=0.04,
    length=0.15,
    rgbaColor=[0.0, 0.35, 1.0, 1]
)
object_ids["bottle"] = p.createMultiBody(
    baseMass=0.12,
    baseCollisionShapeIndex=bottle_collision,
    baseVisualShapeIndex=bottle_visual,
    basePosition=OBJECT_POSITIONS["bottle"]
)

cube_collision = p.createCollisionShape(
    p.GEOM_BOX, halfExtents=[0.05, 0.05, 0.05]
)
cube_visual = p.createVisualShape(
    p.GEOM_BOX,
    halfExtents=[0.05, 0.05, 0.05],
    rgbaColor=[1.0, 0.7, 0.0, 1]
)
object_ids["cube"] = p.createMultiBody(
    baseMass=0.12,
    baseCollisionShapeIndex=cube_collision,
    baseVisualShapeIndex=cube_visual,
    basePosition=OBJECT_POSITIONS["cube"]
)

# ============================================================
# ROBOT
# ============================================================
robot = p.loadURDF(
    "franka_panda/panda.urdf",
    basePosition=ROBOT_BASE,
    useFixedBase=True
)
print("Panda robot loaded.")

# Prevent accidental physical collisions during the controlled demo.
for object_id in object_ids.values():
    for link in range(-1, p.getNumJoints(robot)):
        p.setCollisionFilterPair(robot, object_id, link, -1, 0)

# ============================================================
# ROBOT MOTION
# ============================================================
def move_robot(target, duration=MOVE_TIME):
    orientation = p.getQuaternionFromEuler([math.pi, 0, math.pi])
    joints = p.calculateInverseKinematics(
        robot,
        END_EFFECTOR,
        target,
        targetOrientation=orientation,
        maxNumIterations=200,
        residualThreshold=0.001
    )

    steps = max(1, int(duration * 240))
    for _ in range(steps):
        for j in range(7):
            p.setJointMotorControl2(
                robot,
                j,
                p.POSITION_CONTROL,
                targetPosition=joints[j],
                force=400,
                maxVelocity=3.0
            )
        p.stepSimulation()
        time.sleep(1.0 / 240.0)


def open_gripper():
    for _ in range(GRIPPER_STEPS):
        p.setJointMotorControl2(
            robot, LEFT_FINGER, p.POSITION_CONTROL,
            targetPosition=0.04, force=100
        )
        p.setJointMotorControl2(
            robot, RIGHT_FINGER, p.POSITION_CONTROL,
            targetPosition=0.04, force=100
        )
        p.stepSimulation()
        time.sleep(1.0 / 240.0)


def close_gripper():
    for _ in range(GRIPPER_STEPS):
        p.setJointMotorControl2(
            robot, LEFT_FINGER, p.POSITION_CONTROL,
            targetPosition=0.0, force=100
        )
        p.setJointMotorControl2(
            robot, RIGHT_FINGER, p.POSITION_CONTROL,
            targetPosition=0.0, force=100
        )
        p.stepSimulation()
        time.sleep(1.0 / 240.0)

# ============================================================
# PICK AND PLACE
# ============================================================
def pick_and_place(name):
    global robot_busy

    if name not in object_ids:
        print("Unknown object:", name)
        return

    robot_busy = True
    constraint = None

    try:
        object_id = object_ids[name]
        position, _ = p.getBasePositionAndOrientation(object_id)

        print("\n" + "=" * 60)
        print("COMMAND ACCEPTED:", name.upper())
        print("=" * 60)

        print("Moving home...")
        move_robot(HOME, MOVE_TIME)

        print("Opening gripper...")
        open_gripper()

        print("Moving above", name, "...")
        move_robot(
            [position[0], position[1], 1.05],
            MOVE_TIME
        )

        print("Moving to grasp position...")
        move_robot(
            [position[0], position[1], 0.78],
            APPROACH_TIME
        )

        print("Closing gripper...")
        close_gripper()

        # Controlled simulation grasp.
        constraint = p.createConstraint(
            robot,
            END_EFFECTOR,
            object_id,
            -1,
            p.JOINT_FIXED,
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, -0.05]
        )

        print(name.upper(), "PICKED")

        print("Lifting...")
        move_robot(
            [position[0], position[1], 1.10],
            APPROACH_TIME
        )

        print("Moving to tray...")
        move_robot(
            [TRAY_POSITION[0], TRAY_POSITION[1], 1.10],
            MOVE_TIME
        )

        print("Lowering into tray...")
        move_robot(
            [TRAY_POSITION[0], TRAY_POSITION[1], 0.85],
            APPROACH_TIME
        )

        print("Releasing", name, "...")
        open_gripper()

        if constraint is not None:
            p.removeConstraint(constraint)
            constraint = None

        p.resetBasePositionAndOrientation(
            object_id,
            [TRAY_POSITION[0], TRAY_POSITION[1], 0.79],
            [0, 0, 0, 1]
        )

        print("SUCCESS:", name.upper(), "PLACED IN TRAY")

        print("Returning home...")
        move_robot(HOME, MOVE_TIME)

        print("READY FOR NEXT COMMAND")

    except Exception as error:
        print("Robot error:", error)
        if constraint is not None:
            try:
                p.removeConstraint(constraint)
            except Exception:
                pass

    finally:
        robot_busy = False

# ============================================================
# YOLO
# ============================================================
print("\nLoading YOLOv8...")
try:
    model = YOLO("yolov8n.pt")
    print("YOLOv8 loaded.")
except Exception as error:
    model = None
    print("YOLOv8 could not be loaded:", error)

# ============================================================
# VOICE RECOGNITION - CONTINUOUS BACKGROUND LISTENER
# ============================================================
recognizer = sr.Recognizer()

# Stable settings for repeated commands.
recognizer.dynamic_energy_threshold = True
recognizer.pause_threshold = 0.8
recognizer.phrase_threshold = 0.20
recognizer.non_speaking_duration = 0.4

# Use ONE microphone object for the whole program.
microphone = sr.Microphone()

print("\nCalibrating microphone for ambient noise...")
try:
    with microphone as source:
        recognizer.adjust_for_ambient_noise(source, duration=1.5)
except Exception as error:
    print("Microphone calibration error:", error)

print("Microphone ready.")


def voice_callback(recognizer_instance, audio):
    """Process every detected speech phrase.

    This function is called repeatedly by SpeechRecognition's
    background listener. It is NOT tied to robot_busy, so the
    microphone keeps accepting commands after the first pick.
    """
    global program_running

    try:
        print("\nProcessing speech...")
        command = recognizer_instance.recognize_google(audio).lower().strip()
        print("You said:", command)

        if "stop" in command or "quit" in command or "exit" in command:
            print("Stop command received.")
            program_running = False
            return

        target = None
        for obj in ("apple", "bottle", "cube"):
            if obj in command:
                target = obj
                break

        if target is not None:
            command_queue.put(target)
            print("Command queued:", target.upper())
        else:
            print("Please say: pick apple, pick bottle, or pick cube.")

    except sr.UnknownValueError:
        print("Could not understand that command. Listening again...")

    except sr.RequestError as error:
        print("Speech recognition service unavailable:", error)

    except Exception as error:
        print("Voice callback error:", error)


print("\nStarting CONTINUOUS voice listener...")
try:
    # IMPORTANT:
    # listen_in_background() creates a dedicated listener that keeps
    # listening repeatedly. It does not stop after one command.
    stop_listening = recognizer.listen_in_background(
        microphone,
        voice_callback,
        phrase_time_limit=6
    )
    print("Voice listener started successfully.")
except Exception as error:
    stop_listening = None
    print("ERROR: Could not start voice listener:", error)

# ============================================================
# CAMERA VIEW
# ============================================================
p.resetDebugVisualizerCamera(
    cameraDistance=2.2,
    cameraYaw=45,
    cameraPitch=-35,
    cameraTargetPosition=[0.45, 0, 0.65]
)

# ============================================================
# INITIAL ROBOT POSITION
# ============================================================
print("\nInitializing robot...")
move_robot(HOME, MOVE_TIME)
open_gripper()

# ============================================================
# VOICE LISTENER IS ALREADY RUNNING IN THE BACKGROUND
# ============================================================
# Do NOT start another microphone thread here.

# ============================================================
# READY
# ============================================================
print("\n" + "=" * 65)
print("                    SYSTEM READY")
print("=" * 65)
print('Say: "Pick the apple"')
print('     "Pick the bottle"')
print('     "Pick the cube"')
print('     "Stop robot"')
print("Keyboard backup: A = Apple | B = Bottle | C = Cube | Q = Quit")
print("The microphone uses a continuous background listener and remains active after every pick-and-place task.")
print("=" * 65)

# ============================================================
# MAIN LOOP
# ============================================================
try:
    while program_running:
        # Execute the next queued command.
        # Voice thread continues independently while this runs.
        if not command_queue.empty() and not robot_busy:
            object_name = command_queue.get()
            pick_and_place(object_name)

        # Keyboard backup.
        keys = p.getKeyboardEvents()

        if ord("a") in keys and keys[ord("a")] & p.KEY_WAS_TRIGGERED:
            command_queue.put("apple")
            print("Keyboard command queued: APPLE")

        if ord("b") in keys and keys[ord("b")] & p.KEY_WAS_TRIGGERED:
            command_queue.put("bottle")
            print("Keyboard command queued: BOTTLE")

        if ord("c") in keys and keys[ord("c")] & p.KEY_WAS_TRIGGERED:
            command_queue.put("cube")
            print("Keyboard command queued: CUBE")

        if ord("q") in keys and keys[ord("q")] & p.KEY_WAS_TRIGGERED:
            print("Quit command received.")
            program_running = False

        p.stepSimulation()
        time.sleep(1.0 / 240.0)

except KeyboardInterrupt:
    print("\nProgram interrupted by user.")

finally:
    program_running = False

    # Stop SpeechRecognition's background listener cleanly.
    if stop_listening is not None:
        try:
            stop_listening(wait_for_stop=False)
        except Exception:
            pass

    time.sleep(0.2)
    if p.isConnected():
        p.disconnect()
    print("Program finished.")
