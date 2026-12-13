// No sign-in screens: the app signs in to Firebase anonymously in the background, so the
// server keeps checking a Firebase token on every route. Anonymous sign-in has to be turned on
// in the Firebase console (Authentication > Sign-in method > Anonymous).
import { initializeApp } from 'firebase/app';
import { getAuth, signInAnonymously, onAuthStateChanged } from 'firebase/auth';
import config from '../config';

let auth = null;
let pending = null;

function getFirebaseAuth() {
  if (auth) return auth;
  if (!config.FIREBASE.apiKey) {
    throw new ServerAccessError('no-keys', 'The Firebase keys are missing, so records cannot be sent or read.');
  }
  auth = getAuth(initializeApp(config.FIREBASE));
  return auth;
}

export class ServerAccessError extends Error {
  constructor(code, message) {
    super(message);
    this.code = code;
  }
}

function waitForUser(a) {
  return new Promise((resolve) => {
    const stop = onAuthStateChanged(a, (user) => { stop(); resolve(user); });
  });
}

export async function getIdToken() {
  const a = getFirebaseAuth();
  let user = a.currentUser || (await waitForUser(a));
  if (!user) {
    pending = pending || signInAnonymously(a).finally(() => { pending = null; });
    try {
      user = (await pending).user;
    } catch (err) {
      if (err?.code === 'auth/operation-not-allowed' || err?.code === 'auth/admin-restricted-operation') {
        throw new ServerAccessError('anonymous-off',
          'Anonymous sign-in is off in Firebase, so the server will not accept records yet.');
      }
      if (err?.code === 'auth/network-request-failed') {
        throw new ServerAccessError('offline', 'No internet connection.');
      }
      throw new ServerAccessError('auth', err?.message || 'Could not connect to Firebase.');
    }
  }
  return user.getIdToken();
}
