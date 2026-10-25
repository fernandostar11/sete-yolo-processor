"""One HTTP process; respects Render's PORT and forwards signals to Uvicorn."""
import os
import uvicorn


if __name__=='__main__':
    port=int(os.getenv('PORT','7860'))
    if not 1<=port<=65535:raise ValueError('Invalid PORT')
    uvicorn.run('app:app',host='0.0.0.0',port=port,workers=1,access_log=False)
