#include "server.h"
#include <string.h>
#include <stdlib.h>
#include <errno.h>

#define SERVER_MAX_REQUEST_SIZE (16u * 1024u * 1024u)

void serverSetHandler(Server *s, RequestHandler handler) {
	s->handler = handler;
}

void responseWrite(Response *res, const char *data, uint32 size) {
	free(res->data);
	res->data = malloc(size);
	if (!res->data) return;
	memcpy(res->data, data, size);
	res->size = size;
}

void serverInit(Server *s, uint16 port) {
	s->handler = NULL;
	s->currentRequest.data = NULL;
	s->currentRequest.size = 0;
	s->currentResponse.data = NULL;
	s->currentResponse.size = 0;

	s->server_fd = socket(AF_INET, SOCK_STREAM, 0);
	if (s->server_fd < 0) {
		perror("socket");
		return;
	}

	int opt = 1;
	setsockopt(s->server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

	s->addrlen = sizeof(s->address);
	s->address.sin_family = AF_INET;
	s->address.sin_addr.s_addr = INADDR_ANY;
	s->address.sin_port = htons(port);

	if (bind(s->server_fd, (struct sockaddr *)&s->address, s->addrlen) < 0) {
		perror("bind");
		close(s->server_fd);
		s->server_fd = -1;
		return;
	}

	if (listen(s->server_fd, 8) < 0) {
		perror("listen");
		close(s->server_fd);
		s->server_fd = -1;
	}
}

void serverRun(Server *s) {
	if (s->server_fd < 0) return;

	while (1) {
		int client_fd = accept(s->server_fd, (struct sockaddr *)&s->address, (socklen_t *)&s->addrlen);
		if (client_fd < 0) {
			if (errno == EINTR) continue;
			perror("accept");
			break;
		}

		// read request size header first
		uint32 incoming_size = 0;
		ssize_t nr = recv(client_fd, &incoming_size, sizeof(incoming_size), MSG_WAITALL);
		if (nr != sizeof(incoming_size) || incoming_size == 0 || incoming_size > SERVER_MAX_REQUEST_SIZE) {
			close(client_fd);
			continue;
		}

		free(s->currentRequest.data);
		s->currentRequest.data = NULL;
		s->currentRequest.size = 0;
		free(s->currentResponse.data);
		s->currentResponse.data = NULL;
		s->currentResponse.size = 0;
		// +1: the wire payload is not NUL-terminated and handlers print it with %s
		char *requestBase = malloc(incoming_size + 1);
		if (!requestBase) {
			close(client_fd);
			continue;
		}

		nr = recv(client_fd, requestBase, incoming_size, MSG_WAITALL);
		if (nr != (ssize_t)incoming_size) {
			s->currentRequest.data = requestBase;
			close(client_fd);
			continue;
		}

		requestBase[nr] = '\0';

		// first byte encodes request type, strip it from data the handler sees
		s->currentRequest.type = (requestBase[0] == 1) ? POST : GET;
		s->currentRequest.data = requestBase + 1;
		s->currentRequest.size = (uint32)nr - 1;

		if (s->handler) {
			s->handler(&s->currentRequest, &s->currentResponse);
		}

		// restore pointer before freeing
		s->currentRequest.data = requestBase;

		if (s->currentResponse.data && s->currentResponse.size > 0) {
			send(client_fd, &s->currentResponse.size, sizeof(s->currentResponse.size), MSG_NOSIGNAL);
			send(client_fd, s->currentResponse.data, s->currentResponse.size, MSG_NOSIGNAL);
		}

		close(client_fd);
	}
}

void serverShutdown(Server *s) {
	if (s->server_fd >= 0) {
		close(s->server_fd);
		s->server_fd = -1;
	}
	free(s->currentRequest.data);
	s->currentRequest.data = NULL;
	s->currentRequest.size = 0;
	free(s->currentResponse.data);
	s->currentResponse.data = NULL;
	s->currentResponse.size = 0;
}