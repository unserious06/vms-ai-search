import os
import socket
import time
import threading
from datetime import datetime, timezone
import requests
from dotenv import load_dotenv
from PIL import Image
import io
import base64
import json
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

load_dotenv()

# XProtect Event Server Analytics Event port (default 9090)
ANALYTICS_PORT = int(os.getenv("XPROTECT_ANALYTICS_PORT", 9090))

# Token is valid for 1 hour; refresh 5 min before expiry
TOKEN_LIFETIME_SECONDS = 3600
TOKEN_REFRESH_BUFFER   = 300

# Fixed MIP SDK "Kind" GUID meaning "this FQID points to a Camera".
# Documented in Milestone's Analytics Event / MAD protocol reference.
CAMERA_KIND_GUID = "5135ba21-f1dc-4321-806a-6ce2017343c0"


class XProtectClient:
    def __init__(self):
        self.base_url  = os.getenv("XPROTECT_URL")       # e.g. http://192.168.163.128
        self.username  = os.getenv("XPROTECT_USERNAME")
        self.password  = os.getenv("XPROTECT_PASSWORD")
        self.token          = None
        self._token_expiry  = 0           # unix timestamp when token expires
        self._lock          = threading.Lock()
        self.session        = requests.Session()
        self.session.verify = False       # HTTP-only lab setup

        # Cached after first lookup via get_recording_server_id()
        self._recording_server_id = None

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------

    def authenticate(self):
        """Obtain a new bearer token from the XProtect IDP."""
        url = f"{self.base_url}/api/idp/connect/token"
        payload = {
            "grant_type": "password",
            "username":   self.username,
            "password":   self.password,
            "client_id":  "GrantValidatorClient",
        }
        try:
            response = self.session.post(url, data=payload, timeout=10)
            if response.status_code == 200:
                self.token = response.json()["access_token"]
                self._token_expiry = time.time() + TOKEN_LIFETIME_SECONDS
                print("XProtect: authenticated successfully")
                return self.token
            else:
                print(f"XProtect: authentication failed {response.status_code} — {response.text}")
                return None
        except Exception as e:
            print(f"XProtect: connection error during auth — {e}")
            return None

    def _ensure_token(self):
        """
        Thread-safe token check. Refreshes automatically if the token
        is missing or within TOKEN_REFRESH_BUFFER seconds of expiry.
        """
        with self._lock:
            if not self.token or time.time() >= (self._token_expiry - TOKEN_REFRESH_BUFFER):
                self.authenticate()

    def _headers(self):
        self._ensure_token()
        return {"Authorization": f"Bearer {self.token}"}

    # ------------------------------------------------------------------
    # Camera list
    # ------------------------------------------------------------------

    def get_cameras(self):
        """Return list of {id, name} dicts for all cameras in XProtect."""
        url = f"{self.base_url}/api/rest/v1/cameras"
        try:
            response = self.session.get(url, headers=self._headers(), timeout=10)
            if response.status_code == 200:
                cameras = response.json().get("array", [])
                return [{"id": c["id"], "name": c["name"]} for c in cameras]
            else:
                print(f"XProtect: get_cameras failed {response.status_code}")
                return []
        except Exception as e:
            print(f"XProtect: get_cameras error — {e}")
            return []

    # ------------------------------------------------------------------
    # Recording server lookup (needed for FQID-based analytics events)
    # ------------------------------------------------------------------

    def get_recording_server_id(self):
        """Return the GUID of the recording server (cached after first call)."""
        if self._recording_server_id:
            return self._recording_server_id

        url = f"{self.base_url}/api/rest/v1/recordingServers"
        try:
            response = self.session.get(url, headers=self._headers(), timeout=10)
            if response.status_code == 200:
                servers = response.json().get("array", [])
                if servers:
                    self._recording_server_id = servers[0]["id"]
                    return self._recording_server_id
                print("XProtect: get_recording_server_id — no recording servers returned")
                return None
            else:
                print(f"XProtect: get_recording_server_id failed {response.status_code}")
                return None
        except Exception as e:
            print(f"XProtect: get_recording_server_id error — {e}")
            return None

    
    # ------------------------------------------------------------------
    # Live snapshot
    # ------------------------------------------------------------------

    def get_snapshot(self, camera_id, width=1920, height=1080):
        """
        Fetch a live JPEG frame from XProtect via the API Gateway task endpoint.
        Returns a PIL Image or None on failure.

        Requires API Gateway to be enabled on your XProtect server.
        Default API Gateway port is 8081 — set XPROTECT_URL accordingly,
        e.g.  XPROTECT_URL=http://192.168.163.128:8081
        """
        url = f"{self.base_url}/api/rest/v1/cameras/{camera_id}?task=JpegGetLive"
        try:
            response = self.session.post(
                url,
                headers=self._headers(),
                json={"width": width, "height": height},
                timeout=10,
            )
            if response.status_code == 200:
                data    = response.json()
                result  = data.get("result", {})
                b64_jpeg = result.get("jpegDataAsBase64")
                if not b64_jpeg:
                    print(
                        f"XProtect: get_snapshot — no image data "
                        f"(state={result.get('state')}, "
                        f"frameDateTime={result.get('frameDateTime')})"
                    )
                    return None
                img_bytes = base64.b64decode(b64_jpeg)
                image = Image.open(io.BytesIO(img_bytes))
                image.load()
                return image
            else:
                print(f"XProtect: get_snapshot failed {response.status_code} — {response.text}")
                return None
        except Exception as e:
            print(f"XProtect: get_snapshot error — {e}")
            return None

    # ------------------------------------------------------------------
    # Recorded frame
    # ------------------------------------------------------------------

    def get_recorded_frame(self, camera_id, timestamp, width=1920, height=1080):
        """
        Fetch a frame from XProtect recorded footage at a specific datetime.

        timestamp: Python datetime object (timezone-aware preferred)
        Returns a PIL Image or None on failure.
        """
        if timestamp.tzinfo is None:
            # XProtect expects ISO 8601 with offset
            ts = timestamp.strftime("%Y-%m-%dT%H:%M:%S.000Z")
        else:
            ts = timestamp.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

        url = f"{self.base_url}/api/rest/v1/cameras/{camera_id}?task=JpegGetRecorded"
        try:
            response = self.session.post(
                url,
                headers=self._headers(),
                json={"width": width, "height": height, "time": ts},
                timeout=10,
            )
            if response.status_code == 200:
                # Same structure as get_snapshot, response is JSON with base64 field
                data    = response.json()
                result  = data.get("result", {})
                b64_jpeg = result.get("jpegDataAsBase64")
                if not b64_jpeg:
                    print(f"XProtect: get_recorded_frame — no image data for {ts}")
                    return None
                img_bytes = base64.b64decode(b64_jpeg)
                image = Image.open(io.BytesIO(img_bytes))
                image.load()
                return image
            else:
                print(
                    f"XProtect: get_recorded_frame failed "
                    f"{response.status_code} — {response.text}"
                )
                return None
        except Exception as e:
            print(f"XProtect: get_recorded_frame error — {e}")
            return None

    # ------------------------------------------------------------------
    # Analytics Event > Smart Client alarm
    # ------------------------------------------------------------------

    def send_analytics_event(
        self,
        event_name: str,
        camera_ip: str,
        detections: list = None,
        description: str = "",
        camera_id: str = None,
        server_id: str = None,
    ) -> bool:
        """
        Send an Analytics Event to the XProtect Event Server (port 9090).
        This will fire the matching Alarm Definition in Smart Client.

        Parameters
        ----------
        event_name   : must match the name you created in Management Client
                       under Rules and Events > Analytics Events
        camera_ip    : IP address of the source camera (as registered in XProtect).
                       Used only as a fallback when camera_id/server_id are not given.
        detections   : list of dicts with keys: label, bbox ([x1,y1,x2,y2]),
                       confidence, track_id  — used for bounding box overlay
        description  : optional free-text note shown in the alarm
        camera_id    : camera GUID (from get_cameras()). When provided together
                       with server_id, the event Source is built as a precise
                       FQID instead of matching on IP address.
        server_id    : recording server GUID (from get_recording_server_id()).

        XProtect bounding box coordinates are NORMALISED (0.0–1.0 fractions
        of frame width/height). Pass pixel boxes and the frame dimensions,
        or pre-normalise them. Here we accept pixel boxes and normalise
        assuming 1920×1080 — override FRAME_W / FRAME_H if needed.
        """
        FRAME_W = 1920
        FRAME_H = 1080

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

        # Build ObjectList XML from detections
        object_xml = ""
        if detections:
            for i, det in enumerate(detections):
                x1, y1, x2, y2 = det.get("box", [0, 0, 0, 0])
                top    = round(y1 / FRAME_H, 4)
                left   = round(x1 / FRAME_W, 4)
                bottom = round(y2 / FRAME_H, 4)
                right  = round(x2 / FRAME_W, 4)
                label  = det.get("label", "object")
                tid    = det.get("track_id", i)
                object_xml += f"""
      <Object>
        <ObjectId>{tid}</ObjectId>
        <Type>{label}</Type>
        <BoundingBox>
          <Top>{top}</Top>
          <Left>{left}</Left>
          <Bottom>{bottom}</Bottom>
          <Right>{right}</Right>
        </BoundingBox>
      </Object>"""

        # Source block: precise FQID when camera_id + server_id are given,
        # otherwise fall back to IP-based matching.
        if camera_id and server_id:
            source_xml = f"""    <Source>
      <FQID>
        <ServerId><Id>{server_id}</Id></ServerId>
        <ObjectId>{camera_id}</ObjectId>
        <Kind>{CAMERA_KIND_GUID}</Kind>
      </FQID>
    </Source>"""
        else:
            source_xml = f"""    <Source>
      <Name>{camera_ip}</Name>
    </Source>"""

        xml_body = f"""<?xml version="1.0" encoding="utf-8"?>
<AnalyticsEvent xmlns:i="http://www.w3.org/2001/XMLSchema-instance"
                xmlns="urn:milestone-systems">
  <EventHeader>
    <ID>00000000-0000-0000-0000-000000000000</ID>
    <Timestamp>{now_iso}</Timestamp>
    <Message>{event_name}</Message>
    <Description>{description}</Description>
{source_xml}
  </EventHeader>
  <ObjectList>{object_xml}
  </ObjectList>
</AnalyticsEvent>"""

        host = self.base_url.replace("http://", "").replace("https://", "").split(":")[0]

        http_request = (
            f"POST / HTTP/1.1\r\n"
            f"Host: {host}\r\n"
            f"Content-Type: text/xml\r\n"
            f"Content-Length: {len(xml_body.encode('utf-8'))}\r\n"
            f"Connection: close\r\n"
            f"\r\n"
            f"{xml_body}"
        )

        try:
            with socket.create_connection((host, ANALYTICS_PORT), timeout=5) as sock:
                sock.sendall(http_request.encode("utf-8"))
                response_raw = sock.recv(4096).decode("utf-8", errors="ignore")

            first_line = response_raw.splitlines()[0] if response_raw else ""
            if "200" in first_line:
                if "Warning" in response_raw:
                    warning_line = next(
                        (l for l in response_raw.splitlines() if "Warning" in l), ""
                    )
                    print(f"XProtect analytics event: {warning_line.strip()}")
                else:
                    print(f"XProtect analytics event '{event_name}' sent OK")
                return True
            else:
                print(f"XProtect analytics event failed: {first_line}")
                return False

        except Exception as e:
            print(f"XProtect: send_analytics_event error — {e}")
            return False