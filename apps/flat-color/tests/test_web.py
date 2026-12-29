import json
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from flat_color import project as project_module
from flat_color.web import server
from video_core import masks

WIDTH, HEIGHT, FRAMES = 240, 320, 20
PINK, PURPLE = "#e83eb0", "#7430a8"


def boxes(frame):
    """A big dancer who moves right, and a small one who stays at the edge."""
    return (40 + 2 * frame, 60, 60, 200), (200, 200, 25, 60)


class BrightPeople:
    """Stands in for the model: every bright area is a person."""

    pause = 0.0

    def __call__(self, image):
        time.sleep(self.pause)
        _, labels, stats, _ = cv2.connectedComponentsWithStats((image[..., 0] > 150).astype(np.uint8))
        order = sorted(range(1, len(stats)), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
        return [labels == i for i in order if stats[i, cv2.CC_STAT_AREA] > 300]


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "my dance.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (WIDTH, HEIGHT))
    for frame in range(FRAMES):
        image = np.full((HEIGHT, WIDTH, 3), 60, np.uint8)
        for x, y, w, h in boxes(frame):
            image[y : y + h, x : x + w] = 220
        writer.write(image)
    writer.release()
    return path


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "session", server.Session())
    monkeypatch.setattr(server, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(server.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(masks.MaskStore.__init__, "__defaults__", (tmp_path / "masks",))
    monkeypatch.setattr(project_module, "Fast", BrightPeople)
    monkeypatch.setattr(BrightPeople, "pause", 0.0)
    with TestClient(server.app, base_url="http://localhost") as client:
        yield client


def wait(client):
    for _ in range(300):
        state = client.get("/api/state").json()
        if state["job"]["state"] != "running":
            return state
        time.sleep(0.05)
    raise AssertionError("still running")


def upload(client, path):
    return client.post("/api/video", params={"name": path.name}, content=path.read_bytes())


def find(client, start=0, end=2):
    client.post("/api/find", json={"start": start, "end": end, "model": "fast"}).raise_for_status()
    return wait(client)


def look(**changes):
    return {"palette": [{"background": PINK, "dancer": PURPLE}], **changes}


def picture(client, frame, view="result", **changes):
    response = client.post("/api/frame", json={"frame": frame, "look": look(**changes), "view": view})
    response.raise_for_status()
    return cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]


def test_from_upload_to_exported_video(client, video, tmp_path):
    state = upload(client, video).json()
    assert state["video"]["name"] == "my dance.avi"
    assert state["trim"] == [0, 2]

    state = find(client)
    assert state["job"]["state"] == "finished"
    assert state["project"]["frames"] == FRAMES
    assert len(state["project"]["dancers"]) == 2
    assert state["project"]["main"] == [0]

    client.post("/api/export", json=look(shadows="fake")).raise_for_status()
    state = wait(client)
    assert state["exported"] == "~/dtp-dance/my dance-flat.mp4"
    assert client.get("/api/exported").content[4:8] == b"ftyp"
    # A second export gets its own name.
    client.post("/api/export", json=look()).raise_for_status()
    assert wait(client)["exported"] == "~/dtp-dance/my dance-flat-2.mp4"
    assert len(list((tmp_path / "dtp-dance").iterdir())) == 2


def test_preview_has_the_chosen_colors_and_dancers(client, video):
    upload(client, video)
    find(client)
    (x, y, w, h), (x2, y2, w2, h2) = boxes(10)
    big, small = np.s_[y + 20 : y + h - 20, x + 15 : x + w - 15], np.s_[y2 + 20 : y2 + h2 - 20, x2 + 8 : x2 + w2 - 8]

    image = picture(client, 10)
    assert tuple(image[5, 5]) == (232, 62, 176)
    assert (image[big] == (116, 48, 168)).all()
    assert (image[small] == (232, 62, 176)).all()

    image = picture(client, 10, keep=[1])
    assert (image[big] == (232, 62, 176)).all()
    assert (image[small] == (116, 48, 168)).all()


def test_clicking_picks_the_right_dancer(client, video):
    upload(client, video)
    find(client)
    for dancer, (x, y, w, h) in enumerate(boxes(5)):
        spot = {"frame": 5, "x": (x + w / 2) / WIDTH, "y": (y + h / 2) / HEIGHT}
        assert client.post("/api/pick", json=spot).json() == {"dancer": dancer}
    assert client.post("/api/pick", json={"frame": 5, "x": 0.02, "y": 0.02}).json() == {"dancer": None}


def test_stop_then_carry_on(client, video, monkeypatch):
    monkeypatch.setattr(BrightPeople, "pause", 0.05)
    upload(client, video)
    client.post("/api/find", json={"start": 0, "end": 2, "model": "fast"}).raise_for_status()
    while client.get("/api/state").json()["job"]["done"] < 3:
        time.sleep(0.02)
    assert client.post("/api/find", json={"start": 0, "end": 2, "model": "fast"}).status_code == 409
    client.post("/api/stop")
    state = wait(client)
    assert state["job"]["state"] == "stopped"
    assert state["project"] is None

    state = find(client)
    assert state["project"]["frames"] == FRAMES
    assert state["job"]["total"] < FRAMES  # the frames from before were kept


def test_only_part_of_the_video(client, video):
    upload(client, video)
    assert find(client, start=0.5, end=1.5)["project"]["frames"] == 10


def test_a_file_that_is_not_a_video(client, tmp_path):
    notes = tmp_path / "notes.mov"
    notes.write_text("hello")
    response = upload(client, notes)
    assert response.status_code == 400
    assert response.json()["detail"] == "notes.mov isn't a video. Try an .mp4 or .mov file."
    assert client.get("/api/state").json()["video"] is None


def test_other_websites_are_turned_away(client, video):
    upload(client, video)
    assert client.post("/api/close", headers={"Origin": "http://evil.example"}).status_code == 403
    assert client.get("/api/state", headers={"Host": "evil.example"}).status_code == 400
    assert client.post("/api/close", headers={"Origin": "http://localhost"}).status_code == 200


@pytest.mark.parametrize(
    "bad", [look(keep=[9]), look(shadows="big"), look(lines=99), {"palette": []}, {"palette": [{"background": "red", "dancer": PINK}]}]
)
def test_bad_settings_are_refused(client, video, bad):
    upload(client, video)
    find(client)
    assert client.post("/api/export", content=json.dumps(bad)).status_code in (400, 422)


def test_page_and_its_files_are_served(client):
    page = client.get("/").text
    for file in ("style.css", "app.js", "archivo.woff2"):
        assert file in page
        assert client.get(f"/{file}").status_code == 200
