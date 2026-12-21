// JSON client for editor/server.py. Errors carry the server message.

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function call(method, path, body) {
  const init = { method, headers: {} };
  if (body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch(path, init);
  } catch (err) {
    throw new ApiError('Editor server is not reachable', 0);
  }
  let data = null;
  try {
    data = await res.json();
  } catch {
    throw new ApiError(`Unexpected reply (${res.status})`, res.status);
  }
  if (!res.ok || data.ok === false) throw new ApiError(data.error || `Request failed (${res.status})`, res.status);
  return data;
}

export const api = {
  state: () => call('GET', '/api/state'),
  meshes: keys => call('GET', '/api/mesh?keys=' + keys.join(',')),
  load: path => call('POST', '/api/scene/load', { path }),
  upload: (filename, data_base64) => call('POST', '/api/scene/upload', { filename, data_base64 }),
  pick: body => call('POST', '/api/pick', body),
  edit: body => call('POST', '/api/edit', body),
  time: time => call('POST', '/api/time', { time }),
  undo: () => call('POST', '/api/undo', {}),
  redo: () => call('POST', '/api/redo', {}),
  photoreal: body => call('POST', '/api/render/photoreal', body),
  preview: body => call('POST', '/api/render/preview', body),
};
