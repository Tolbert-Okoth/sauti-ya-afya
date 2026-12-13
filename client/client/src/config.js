// Where the app talks to. Local runs use the local server and engine; anything else uses Render.
const env = import.meta.env;
const isLocal = ['localhost', '127.0.0.1'].includes(window.location.hostname);

const SERVER_URL = env.REACT_APP_SERVER_URL || (isLocal ? 'http://localhost:5000' : 'https://sauti-ya-afya.onrender.com');
const AI_URL = env.REACT_APP_AI_URL || (isLocal ? 'http://localhost:8000' : 'https://sauti-ya-afya-1.onrender.com');

const config = {
  SERVER_URL,
  API_BASE_URL: `${SERVER_URL}/api`,
  AI_URL,
  ENGINE_API_KEY: env.REACT_APP_ENGINE_API_KEY || '',
  FIREBASE: {
    apiKey: env.REACT_APP_FIREBASE_API_KEY,
    authDomain: env.REACT_APP_FIREBASE_AUTH_DOMAIN,
    projectId: env.REACT_APP_FIREBASE_PROJECT_ID,
    storageBucket: env.REACT_APP_FIREBASE_STORAGE_BUCKET,
    messagingSenderId: env.REACT_APP_FIREBASE_MESSAGING_SENDER_ID,
    appId: env.REACT_APP_FIREBASE_APP_ID,
  },
};

export default config;
