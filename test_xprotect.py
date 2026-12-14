from xprotect_client import XProtectClient

client = XProtectClient()

# Step 1: authenticate
print("--- Testing authentication ---")
token = client.authenticate()
if not token:
    print("FAILED: could not get token. Check your .env credentials and VM IP.")
    exit()
print(f"Token received (first 50 chars): {token[:50]}...")

# Step 2: list cameras
print("\n--- Testing camera list ---")
cameras = client.get_cameras()
if not cameras:
    print("FAILED: no cameras returned.")
    exit()
print(f"Found {len(cameras)} camera(s):")
for cam in cameras:
    print(f"  ID: {cam['id']} | Name: {cam['name']}")

# Step 3: grab a snapshot from first camera
print("\n--- Testing snapshot ---")
first_camera_id = cameras[0]["id"]
image = client.get_snapshot(first_camera_id)
if image:
    image.save("test_snapshot.jpg")
    print(f"Snapshot saved as test_snapshot.jpg ({image.width}x{image.height})")
else:
    print("FAILED: could not get snapshot.")