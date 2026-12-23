// IndexedDB persistence + dev-server auto-loader for Quake PAK files

const DB_NAME = 'quake-webgpu-paks';
const STORE_NAME = 'files';

export interface PakFileEntry {
  name: string; // e.g. 'pak0.pak'
  data: Uint8Array;
}

function openDB(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      if (!req.result.objectStoreNames.contains(STORE_NAME)) {
        req.result.createObjectStore(STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function savePakToDB(name: string, data: Uint8Array): Promise<void> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).put(data, name.toLowerCase());
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function loadPaksFromDB(): Promise<PakFileEntry[]> {
  try {
    const db = await openDB();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const store = tx.objectStore(STORE_NAME);
      const keysReq = store.getAllKeys();
      const valsReq = store.getAll();
      tx.oncomplete = () => {
        const keys = keysReq.result as string[];
        const vals = valsReq.result as Uint8Array[];
        const out: PakFileEntry[] = [];
        for (let i = 0; i < keys.length; i++) {
          if (vals[i] instanceof Uint8Array && vals[i].byteLength > 12) {
            out.push({ name: keys[i], data: vals[i] });
          }
        }
        resolve(out);
      };
      tx.onerror = () => reject(tx.error);
    });
  } catch {
    return [];
  }
}

export async function tryFetchLocalPaks(
  onProgress?: (msg: string) => void
): Promise<PakFileEntry[]> {
  const found: PakFileEntry[] = [];
  for (const name of ['pak0.pak', 'pak1.pak']) {
    try {
      onProgress?.(`Checking id1/${name}...`);
      const res = await fetch(new URL(`id1/${name}`, document.baseURI).href);
      if (!res.ok) continue;
      const contentType = res.headers.get('content-type') || '';
      if (contentType.includes('text/html')) continue;
      const buf = new Uint8Array(await res.arrayBuffer());
      // Validate 'PACK' magic header
      if (
        buf.byteLength > 12 &&
        buf[0] === 0x50 &&
        buf[1] === 0x41 &&
        buf[2] === 0x43 &&
        buf[3] === 0x4b
      ) {
        found.push({ name, data: buf });
      }
    } catch {
      // Not present locally
    }
  }
  return found;
}
