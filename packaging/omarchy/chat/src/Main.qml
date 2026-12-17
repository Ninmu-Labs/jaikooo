import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

ApplicationWindow {
    id: win
    width: 780
    height: 600
    minimumWidth: 540
    minimumHeight: 400
    visible: true
    title: qsTr("Jaikooo Chat")
    font.pixelSize: theme.textSize + 2
    color: theme.background
    Material.theme: theme.light ? Material.Light : Material.Dark
    Material.accent: theme.accent
    Material.background: theme.background
    Material.foreground: theme.foreground

    readonly property bool rtl: Qt.locale(translator.language).textDirection === Qt.RightToLeft
    readonly property bool streaming: backend.busy && !backend.checking && pending !== ""
    property string pending: ""
    function metrics(ttft, rate) {
        const locale = translator.language ? Qt.locale() : Qt.locale("en")
        return qsTr("TTFT %1 ms   ·   %2 tok/s").arg(ttft.toLocaleString(locale, 'f', 1))
            .arg(rate > 0 ? rate.toLocaleString(locale, 'f', 1) : "—")
    }
    function send() {
        if (!backend.model || backend.busy || !input.text.trim()) return
        pending = input.text.trim()
        input.clear()
        backend.send(pending)
        input.forceActiveFocus()
    }
    function clearChat() {
        backend.clear()
        if (!backend.model) backend.refresh(false)
        turns.clear()
        pending = ""
        input.clear()
        input.forceActiveFocus()
    }
    Component.onCompleted: backend.refresh(false)
    Connections {
        target: backend
        function onCompleted() {
            turns.append({ question: win.pending, response: backend.answer })
            win.pending = ""
            input.clear()
        }
        function onChanged() {
            if (!backend.busy && win.pending) {
                input.text = win.pending
                win.pending = ""
            }
        }
    }
    ListModel { id: turns }

    Shortcut { sequence: "F1"; onActivated: help.visible ? help.close() : help.open() }
    Shortcut { sequence: "Ctrl+?"; onActivated: help.visible ? help.close() : help.open() }
    Shortcut { sequence: "Ctrl+Q"; onActivated: win.close() }
    Shortcut { sequence: "Ctrl+W"; onActivated: win.close() }
    Shortcut { sequence: "Ctrl+L"; onActivated: win.clearChat() }
    Shortcut { sequence: "Ctrl+R"; enabled: !backend.busy; onActivated: backend.refresh(true) }
    Shortcut { sequence: "Escape"; enabled: backend.busy && !help.visible; onActivated: backend.cancel() }

    component ActionButton: Button {
        focusPolicy: Qt.TabFocus
        Material.roundedScale: theme.radius
        font.capitalization: Font.MixedCase
    }
    component Line: Rectangle {
        Layout.fillWidth: true
        implicitHeight: 1
        color: Qt.alpha(theme.foreground, 0.17)
    }
    component Message: TextEdit {
        width: parent.width
        textFormat: TextEdit.PlainText
        readOnly: true
        selectByMouse: true
        wrapMode: TextEdit.Wrap
        color: theme.foreground
        font: win.font
        selectionColor: theme.colors.selection
        selectedTextColor: theme.foreground
    }
    component Turn: Column {
        required property string question
        required property string response
        width: parent.width
        spacing: 6
        Label { text: qsTr("You"); font.bold: true; color: theme.accent }
        Message { text: parent.question }
        Label { topPadding: 10; text: "Jaikooo"; font.bold: true }
        Message { text: parent.response || "…" }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 18
        spacing: 10
        LayoutMirroring.enabled: win.rtl
        LayoutMirroring.childrenInherit: true
        RowLayout {
            Layout.fillWidth: true
            Image { source: "qrc:/jaikooo.svg"; sourceSize: Qt.size(36, 36) }
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 3
                Label {
                    objectName: "model"
                    Layout.fillWidth: true
                    textFormat: Text.PlainText
                    text: backend.model || win.title
                    elide: Text.ElideMiddle
                    font.bold: true
                }
                Label {
                    objectName: "metrics"
                    Layout.fillWidth: true
                    elide: Text.ElideRight
                    opacity: 0.8
                    text: backend.checking ? qsTr("Checking…")
                          : backend.ttft >= 0 ? win.metrics(backend.ttft, backend.rate)
                          : win.streaming ? qsTr("Waiting for the first token…")
                          : backend.busy ? qsTr("Connecting…") : qsTr("Local chat")
                }
            }
            ActionButton {
                objectName: "sanity"
                text: qsTr("Sanity Check")
                enabled: !backend.busy
                onClicked: backend.refresh(true)
            }
            ActionButton { text: qsTr("Clear"); onClicked: win.clearChat() }
        }
        Line {}
        RowLayout {
            visible: backend.error !== ""
            Label {
                objectName: "banner"
                Layout.fillWidth: true
                wrapMode: Text.Wrap
                textFormat: Text.PlainText
                color: theme.colors.red
                text: backend.error === "offline" ? qsTr("Daemon offline. Start jaikooo.service and retry.")
                    : backend.error === "limit" ? qsTr("Conversation too long. Clear it or shorten your message.")
                    : backend.error === "stream" ? qsTr("Incomplete response. Try sending again.")
                    : qsTr("Request failed (%1).").arg(backend.error)
            }
            ActionButton { text: qsTr("Retry"); enabled: !backend.busy; onClicked: backend.refresh(false) }
        }
        Flickable {
            id: transcript
            Layout.fillWidth: true
            Layout.fillHeight: true
            contentWidth: width
            contentHeight: Math.max(height, thread.implicitHeight)
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar {}
            onContentHeightChanged: if (!moving) contentY = Math.max(0, contentHeight - height)
            Column {
                id: thread
                width: parent.width - 14
                spacing: 24
                Repeater {
                    model: turns
                    delegate: Turn {}
                }
                Turn {
                    visible: win.streaming
                    question: win.pending
                    response: backend.answer
                }
                Column {
                    width: parent.width
                    visible: backend.results.length > 0
                    spacing: 10
                    Repeater {
                        model: backend.results
                        delegate: RowLayout {
                            required property var modelData
                            width: parent.width
                            spacing: 12
                            Label {
                                text: modelData.ok ? "PASS" : "FAIL"
                                color: modelData.ok ? theme.colors.green : theme.colors.red
                                font.bold: true
                            }
                            Label {
                                Layout.fillWidth: true
                                wrapMode: Text.Wrap
                                text: modelData.name === "Health + models" ? qsTr("Health and models")
                                    : modelData.name === "Arithmetic" ? qsTr("Arithmetic")
                                    : modelData.name === "Code" ? qsTr("Code") : "JSON"
                            }
                            Label {
                                text: modelData.ttft >= 0 ? win.metrics(modelData.ttft, modelData.rate) : modelData.error
                                textFormat: Text.PlainText
                            }
                        }
                    }
                }
            }
            Label {
                visible: !turns.count && !backend.busy && !backend.results.length
                anchors.centerIn: parent
                width: parent.width - 16
                horizontalAlignment: Text.AlignHCenter
                wrapMode: Text.Wrap
                opacity: 0.75
                text: backend.model ? qsTr("Send a message to start a local conversation.") : "systemctl --user start jaikooo"
            }
        }
        Line {}
        RowLayout {
            Layout.fillWidth: true
            ScrollView {
                Layout.fillWidth: true
                Layout.preferredHeight: Math.min(128, Math.max(56, input.implicitHeight))
                TextArea {
                    id: input
                    objectName: "input"
                    focus: true
                    readOnly: win.streaming
                    textFormat: TextEdit.PlainText
                    placeholderText: qsTr("Message")
                    wrapMode: TextEdit.Wrap
                    Material.roundedScale: theme.radius
                    Keys.onPressed: event => {
                        if ((event.key === Qt.Key_Return || event.key === Qt.Key_Enter)
                            && !(event.modifiers & Qt.ShiftModifier) && !input.inputMethodComposing) {
                            event.accepted = true
                            win.send()
                        }
                    }
                }
            }
            ActionButton {
                id: sendButton
                text: backend.busy ? qsTr("Stop") : qsTr("Send")
                enabled: backend.busy || (!!backend.model && !!input.text.trim())
                highlighted: enabled
                onClicked: backend.busy ? backend.cancel() : win.send()
                contentItem: Label {
                    text: sendButton.text
                    font: sendButton.font
                    color: sendButton.enabled ? theme.accentForeground : theme.foreground
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                }
            }
        }
    }

    Popup {
        id: help
        objectName: "help"
        anchors.centerIn: Overlay.overlay
        modal: true
        focus: true
        padding: 24
        background: Rectangle { color: theme.background; border.color: theme.colors.selection; radius: theme.radius }
        ColumnLayout {
            spacing: 10
            LayoutMirroring.enabled: win.rtl
            LayoutMirroring.childrenInherit: true
            Repeater {
                model: [["Enter", qsTr("Send")], ["Shift+Enter", qsTr("New line")], ["Esc", qsTr("Stop")],
                        ["Ctrl+R", qsTr("Sanity Check")], ["Ctrl+L", qsTr("Clear")],
                        ["F1 / Ctrl+?", qsTr("Shortcuts")], ["Ctrl+Q / Ctrl+W", qsTr("Close")]]
                delegate: RowLayout {
                    required property var modelData
                    spacing: 18
                    Label { Layout.preferredWidth: 150; text: modelData[0]; color: theme.accent; font.bold: true }
                    Label { text: modelData[1] }
                }
            }
        }
    }
}
