# Google Drive and tab collaboration

Choose **File → Google Drive** and enter the public client ID of a web application with the Drive API enabled. Register the exact JavaScript origin shown in the panel. Use localhost or HTTPS. Click **Connect** to load Google Identity Services, allow pop-ups and select **Authorize**. Never enter a client secret.

Only the client ID stays in local storage. The dialog keeps the token in memory and discards it on close. Closing the dialog leaves your Google account authorization in place. Loading the [browser token flow](https://developers.google.com/identity/oauth2/web/guides/use-token-model) lets Google's script run on the notebook page.

The [drive.file scope](https://developers.google.com/workspace/drive/api/guides/api-specific-auth) lists files authorized for this application. **Save a copy** creates a new .irstnb file with outputs. Refresh the list and choose a filename to import it. The import limit is 16 MiB. For an existing file outside this scope, download it from Drive and open it from the File menu.

## Work in two browser tabs

Enable **File → Collaborate across tabs** in both tabs of the same session. Each save announces only a revision number. The receiving tab fetches the document from the server with its own key. Download a copy of local changes before reloading after a conflict. Synchronization operates on saved notebooks without character-level merging. Reloading the page disables it.

Run `python3 notebook/tests/drive-tabs.py` with Playwright and Chrome or Chromium. The test uses two real tabs with simulated server and Google responses.
