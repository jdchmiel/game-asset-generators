import json
import uuid
import urllib.request
import urllib.parse
import websocket  # pip install websocket-client
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()
COMFYUI_SERVER_ADDRESS = "192.168.1.151:8188"
CLIENT_ID = str(uuid.uuid4())

class AssetRequest(BaseModel):
    prompt: str

def queue_prompt(prompt_workflow):
    p = {"prompt": prompt_workflow, "client_id": CLIENT_ID}
    data = json.dumps(p).encode('utf-8')
    req = urllib.request.Request(f"http://{COMFYUI_SERVER_ADDRESS}/prompt", data=data)
    return json.loads(urllib.request.urlopen(req).read().decode('utf-8'))

def wait_for_image(ws, prompt_id):
    while True:
        out = ws.recv()
        if isinstance(out, str):
            message = json.loads(out)
            if message['type'] == 'executing':
                data = message['data']
                if data['node'] is None and data['prompt_id'] == prompt_id:
                    break # Execution is finished
    
    # Fetch history to find the filenames
    url = f"http://{COMFYUI_SERVER_ADDRESS}/history/{prompt_id}"
    with urllib.request.urlopen(url) as response:
        history = json.loads(response.read().decode('utf-8'))
    
    node_outputs = history[prompt_id]['outputs']
    for node_id in node_outputs:
        if 'images' in node_outputs[node_id]:
            return node_outputs[node_id]['images'][0]['filename']
    return None

@app.post("/generate-asset")
async def generate_asset(request: AssetRequest):
    try:
        # Load your saved API workflow
        with open("workflow_api.json", "r") as f:
            workflow = json.load(f)
        
        # Dynamically inject the agent's prompt into your positive prompt node
        # (Replace "6" with the actual node ID of your Positive CLIP Text Encode node)
        workflow["6"]["inputs"]["text"] = f"pixel art, {request.prompt}, retro game sprite, isolated background"
        
        # Connect to ComfyUI WebSockets
        ws = websocket.WebSocket()
        ws.connect(f"ws://{COMFYUI_SERVER_ADDRESS}/view?client_id={CLIENT_ID}")
        
        # Queue the job and wait for the image filename
        prompt_info = queue_prompt(workflow)
        prompt_id = prompt_info['prompt_id']
        filename = wait_for_image(ws, prompt_id)
        ws.close()
        
        if filename:
            # Return the direct URL where the agent can download the asset
            return {"status": "success", "image_url": f"http://{COMFYUI_SERVER_ADDRESS}/view?filename={filename}&type=output"}
        raise HTTPException(status_code=500, detail="Failed to retrieve generated image.")
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

