#include "backend.h"

#include <QJsonDocument>
#include <QJsonObject>
#include <QNetworkProxy>
#include <QRegularExpression>
#include <QTimer>

namespace {
struct Check {
    const char *name;
    const char *prompt;
    const char *expected;
};

// Match the requested tiny language exactly. Never run model-generated code.
// For the single JSON member this also rejects duplicates, fences and trailing text.
const Check checks[] = {
    {"Arithmetic", "What is 17 + 25? Reply with the number only.", "42"},
    {"Code", "Write only the Python expression to multiply x by 2, using * and no markdown.", R"((?:x\s*\*\s*2|2\s*\*\s*x))"},
    {"JSON", "Return only a JSON object with the single key ok and boolean value true.", R"([ \r\n\t]*\{[ \r\n\t]*"ok"[ \r\n\t]*:[ \r\n\t]*true[ \r\n\t]*\}[ \r\n\t]*)"}
};

QJsonObject message(const QString &role, const QString &text) {
    return {{"role", role}, {"content", text}};
}
}

Backend::Backend(quint16 port) : base(QString("http://127.0.0.1:%1").arg(port)) {
    network.setProxy(QNetworkProxy::NoProxy);
    network.setRedirectPolicy(QNetworkRequest::ManualRedirectPolicy);
}

void Backend::refresh(bool sanity) {
    if (busy()) return;
    checking = sanity;
    passed = true;
    results.clear();
    request(Health);
}

void Backend::send(const QString &text) {
    if (busy() || model.isEmpty() || text.trimmed().isEmpty()) return;
    prompt = text;
    results.clear();
    request(Chat);
}

void Backend::cancel() {
    if (!reply) return;
    reply->disconnect(this);
    reply->abort();
    reply->deleteLater();
    reply = nullptr;
    checking = false;
    answer.clear();
    error.clear();
    emit changed();
}

void Backend::clear() {
    cancel();
    history = {};
    results.clear();
    answer.clear();
    error.clear();
    ttft = -1;
    rate = 0;
    emit changed();
}

void Backend::request(Step next) {
    step = next;
    bytes = pieces = 0;
    ttft = -1;
    rate = 0;
    done = false;
    buffer.clear();
    answer.clear();
    error.clear();
    const bool stream = step >= Chat;
    const QString path = stream ? "/v1/chat/completions" : step == Health ? "/health" : "/v1/models";
    QNetworkRequest req{QUrl(base + path)};
    req.setTransferTimeout(stream ? 30000 : 3000);
    clock.start();
    if (stream) {
        QJsonArray messages = checking ? QJsonArray{} : history;
        messages.append(message("user", checking ? QString(checks[step - Arithmetic].prompt) : prompt));
        QJsonObject body{{"model", model}, {"messages", messages}, {"stream", true},
                         {"enable_thinking", false}, {"temperature", 0}, {"seed", 1},
                         {"max_tokens", checking ? 32 : 512}};
        if (step == Json) body.insert("response_format", QJsonObject{{"type", "json_object"}});
        req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
        const auto payload = QJsonDocument(body).toJson(QJsonDocument::Compact);
        if (payload.size() > 512 * 1024) {
            error = "limit";
            emit changed();
            return;
        }
        reply = network.post(req, payload);
    } else {
        reply = network.get(req);
    }
    reply->setReadBufferSize(65536);
    connect(reply, &QNetworkReply::readyRead, this, &Backend::consume);
    connect(reply, &QNetworkReply::finished, this, &Backend::finish);
    QTimer::singleShot(stream ? (checking ? 45000 : 180000) : 5000, reply, &QNetworkReply::abort);
    emit changed();
}

void Backend::consume() {
    const QByteArray data = reply->readAll();
    bytes += data.size();
    if (bytes > (step >= Chat ? 1048576 : 65536)) {
        error = "oversize";
        reply->abort();
        return;
    }
    buffer += data;
    if (step < Chat || reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt() != 200)
        return;

    // Keep partial lines as bytes, including when a read splits a UTF-8 character.
    while (buffer.contains('\n')) {
        const auto end = buffer.indexOf('\n');
        QByteArray line = buffer.left(end).trimmed();
        buffer.remove(0, end + 1);
        if (!line.startsWith("data:")) continue;
        line = line.mid(5).trimmed();
        if (line == "[DONE]") {
            done = true;
            break;
        }
        const auto event = QJsonDocument::fromJson(line).object();
        if (event.isEmpty() || event.contains("error")) {
            error = "stream";
            reply->abort();
            return;
        }
        const auto choices = event.value("choices").toArray();
        const auto text = choices.at(0).toObject().value("delta").toObject().value("content").toString();
        if (!text.isEmpty()) {
            const double now = clock.nsecsElapsed() / 1e6;
            if (!pieces++) ttft = now;
            answer += text;
            if (now - ttft >= 1) rate = (pieces - 1) * 1000 / (now - ttft);
        }
        const auto stats = event.value("jaikooo_stats").toObject(event.value("timings").toObject());
        const double decode = stats.value("decode_tps").toDouble();
        if (decode > 0) rate = decode;
    }
    emit changed();
}

void Backend::report(bool ok) {
    passed &= ok;
    QVariantMap row{{"name", step <= Models ? "Health + models" : checks[step - Arithmetic].name},
                    {"ok", ok}, {"ttft", ttft}, {"rate", rate}, {"error", error}};
    results.append(row);
    emit checkResult(row);
}

void Backend::finish() {
    const int status = reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
    if (error.isEmpty() && (status != 200 || reply->error() != QNetworkReply::NoError))
        error = status && status != 200 ? QString("HTTP %1").arg(status) : "offline";
    reply->deleteLater();
    reply = nullptr;

    if (step <= Models) {
        const auto obj = QJsonDocument::fromJson(buffer).object();
        if (step == Health && error.isEmpty() && obj.value("status") == "ok")
            return request(Models);
        model = step == Models && error.isEmpty()
            ? obj.value("data").toArray().at(0).toObject().value("id").toString().trimmed() : QString();
        if (model.isEmpty() || model.size() > 256 || model.contains(QRegularExpression("[[:cntrl:]]"))) {
            model.clear();
            if (error.isEmpty()) error = "invalid";
        }
        if (checking) {
            report(error.isEmpty());
            if (passed) return request(Arithmetic);
        }
    } else {
        if (error.isEmpty() && (!done || answer.trimmed().isEmpty())) error = "stream";
        if (checking) {
            const QRegularExpression pattern(QRegularExpression::anchoredPattern(checks[step - Arithmetic].expected));
            report(error.isEmpty() && pattern.match(step == Json ? answer : answer.trimmed()).hasMatch());
            if (step != Json && error != "offline") return request(Step(step + 1));
        } else if (error.isEmpty()) {
            history.append(message("user", prompt));
            history.append(message("assistant", answer));
            emit completed();
        }
    }
    if (error == "offline") model.clear();
    if (checking) {
        checking = false;
        emit checksFinished(passed);
    }
    emit changed();
}
